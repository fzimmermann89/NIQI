"""Train NIQI on one GPU in strict FP32 (default: 20k steps, 1536 integration samples).

The sampler caches header tensors. Training uses an FP32 reduction for the affine-geometry gradient,
a compiled motion network with a factorized first layer and frozen static fields during motion-only steps.
Checkpoints contain the trained fields only and cannot be used to resume training.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import matplotlib
import numpy as np
import torch
from torch.nn import functional as F  # noqa: N812

import model as niqi

COIL_PERMUTATION_SEED = 87321
Network = Callable[[torch.Tensor], torch.Tensor]


class AffineTransform(torch.autograd.Function):
    """Per-acquisition affine map with an FP32 product-and-sum gradient for the matrix.

    Autograd computes the matrix gradient of the einsum as a batched matrix product with a 3x3 output and about
    10^6 summands, which is slow in FP32. The forward pass is unchanged.
    """

    @staticmethod
    def forward(  # noqa: D102
        ctx: torch.autograd.function.FunctionCtx, coordinates: torch.Tensor, matrix: torch.Tensor
    ) -> torch.Tensor:
        ctx.save_for_backward(coordinates, matrix)
        return torch.einsum('bfai,bji->bfaj', coordinates, matrix)

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, gradient: torch.Tensor) -> tuple[torch.Tensor | None, ...]:  # noqa: D102
        coordinates, matrix = ctx.saved_tensors
        gradient_coordinates = gradient_matrix = None
        if ctx.needs_input_grad[0]:
            gradient_coordinates = torch.einsum('bfaj,bji->bfai', gradient, matrix)
        if ctx.needs_input_grad[1]:
            batch_size = gradient.shape[0]
            gradient = gradient.reshape(batch_size, -1, 3)
            coordinates = coordinates.reshape(batch_size, -1, 3)
            gradient_matrix = (gradient.unsqueeze(-1) * coordinates.unsqueeze(-2)).sum(1)
        return gradient_coordinates, gradient_matrix


class TensorSampler(torch.nn.Module):
    """Measurement sampler with the acquisition header converted to tensors once.

    Draws the same random numbers in the same order as ``MeasurementSampler`` and returns the same outputs.
    """

    def __init__(self, sampler: torch.nn.Module, balanced_integers: Callable, unsqueeze_right: Callable) -> None:
        """Copy settings and geometry parameters from the trainer's sampler.

        Parameters
        ----------
        sampler
            the trainer's ``MeasurementSampler``. Its geometry parameters are shared, not copied.
        balanced_integers
            the trainer's ``sample_balanced_integers``.
        unsqueeze_right
            ``mr2.utils.unsqueeze_right``.
        """
        super().__init__()
        self.balanced_integers = balanced_integers
        self.unsqueeze_right = unsqueeze_right
        for name in ('batch_size', 'N_mc', 'fov', 'slice_sigma', 'fjitter_scale', 'pjitter_scale', 'n_rotations',
                     'n_stacks', 'n_slices', 'position_mean', 'pos_adj', 'affine_adj'):  # fmt: skip
            setattr(self, name, getattr(sampler, name))
        self.data = sampler.data.data
        shape = self.data.shape
        acq_info = sampler.data.header.acq_info
        self.rotation_matrices = acq_info.orientation.as_matrix().expand(*shape, 3, 3)
        self.positions = torch.stack(acq_info.position.zyx, dim=-1).expand(*shape, 3)
        self.inversion_times = acq_info.user.float1.expand(shape)
        self.wall_times = acq_info.user.float2.expand(shape)
        self.cardiac_phases = acq_info.user.float0.expand(shape)

    def forward(self, enable_geometry: bool = True) -> tuple:
        """Draw readouts and Monte Carlo integration points (see ``MeasurementSampler.forward``)."""
        *_, n_spokes, n_readout = self.data.shape
        batch_size, n_mc, device = self.batch_size, self.N_mc, self.data.device
        rotation = self.balanced_integers(self.n_rotations, batch_size, device=device)
        stack = self.balanced_integers(self.n_stacks, batch_size, device=device)
        slice_in_stack = torch.randint(0, high=self.n_slices, size=(batch_size,), device=device)
        spoke = torch.randint(0, high=n_spokes, size=(batch_size,), device=device)
        readout_jitter = (torch.rand(batch_size, n_readout, device=device) - 0.5) * self.fjitter_scale
        readout = (torch.arange(n_readout, device=device)[None, :] + readout_jitter) / n_readout - 0.5
        projection_jitter = (torch.rand(batch_size, n_readout, n_mc, device=device) - 0.5) * self.pjitter_scale
        projection = (torch.arange(n_mc, device=device)[None, None, :] + projection_jitter) / n_mc - 0.5
        angle = self.unsqueeze_right(spoke.double(), 2) * (math.pi * 0.618034)
        cosine, sine = torch.cos(angle).float(), torch.sin(angle).float()
        x = projection * cosine + readout[..., None] * sine
        y = -projection * sine + readout[..., None] * cosine
        z = torch.randn(batch_size, n_readout, n_mc, device=device) * (self.slice_sigma / self.fov)
        coordinates = torch.stack((z, x, y), dim=-1)
        index = (rotation, stack, slice_in_stack, 0, 0, spoke, 0)
        matrix = self.rotation_matrices[index][:, None, None]
        position = (self.positions[index].float() - self.position_mean) / self.fov
        # Same matrix @ vector product and dtype promotion as mr2's Rotation
        dtype = torch.promote_types(matrix.dtype, coordinates.dtype)
        coordinates = (matrix.to(dtype) @ coordinates.to(dtype).unsqueeze(-1)).squeeze(-1) + position[:, None, None]
        if enable_geometry:
            coordinates = coordinates + 0.5 * AffineTransform.apply(coordinates, self.affine_adj[rotation, stack])
            coordinates = coordinates + self.pos_adj[rotation, stack][:, None, None]
        coordinates = coordinates / 2**0.5 + 0.5
        measured = self.data[rotation, stack, slice_in_stack, :, 0, spoke, :].movedim(1, -1)
        shape = (*coordinates.shape[:-1], -1)
        coordinates = coordinates.flatten(end_dim=-2)
        inversion_time = self.unsqueeze_right(self.inversion_times[index].float(), 2)
        wall_time = self.unsqueeze_right(self.wall_times[index].float(), 3).broadcast_to(shape).flatten(end_dim=-2)
        cardiac_phase = self.unsqueeze_right(self.cardiac_phases[index].float(), 3).broadcast_to(shape)
        cardiac_phase = cardiac_phase.flatten(end_dim=-2).remainder(1.0) - 0.5
        return measured, coordinates, shape, inversion_time, wall_time, cardiac_phase


def factorized_motion(
    projected: torch.Tensor,
    readout_phase: torch.Tensor,
    weight0: torch.Tensor,
    bias0: torch.Tensor,
    weight1: torch.Tensor,
    bias1: torch.Tensor,
    weight2: torch.Tensor,
    harmonics: torch.Tensor,
    reference_features: torch.Tensor,
    reference_phase: torch.Tensor,
    alpha: torch.Tensor,
) -> torch.Tensor:
    """Evaluate ``MotionNet`` with its first layer split into a spatial and a per-readout temporal part.

    The cardiac phase is constant along a readout, so the temporal half of the first layer is computed once per
    readout instead of once per point.

    Parameters
    ----------
    projected
        spatial coordinates times the Fourier feature frequencies, shape ``(readouts * n_mc, features)``.
    readout_phase
        cardiac phase of each readout, shape ``(readouts, 1)``.
    weight0, bias0, weight1, bias1, weight2
        weights of the motion MLP.
    harmonics, reference_features, reference_phase, alpha
        buffers of ``MotionNet``.

    Returns
    -------
        displacement of each point, shape ``(readouts * n_mc, 3)``.
    """
    n_readouts = readout_phase.shape[0]
    spatial_features = torch.cat((projected.sin(), projected.cos()), -1)
    angle = 2 * math.pi * (readout_phase + 0.5).remainder(1.0) * harmonics
    temporal_features = torch.cat((angle.sin(), angle.cos()), dim=-1) - reference_features
    n_spatial = spatial_features.shape[-1]
    spatial = F.linear(spatial_features, weight0[:, :n_spatial])
    temporal = F.linear(temporal_features, weight0[:, n_spatial:], bias0)
    hidden = F.leaky_relu(spatial.reshape(n_readouts, -1, weight0.shape[0]) + temporal[:, None], 0.01)
    hidden = F.leaky_relu(F.linear(hidden, weight1, bias1), 0.01)
    phase = (readout_phase + 0.5).remainder(1.0)
    gate = 0.5 * (1 - torch.cos(2 * math.pi * (phase - reference_phase)))
    return (alpha * gate[:, None] * F.linear(hidden, weight2)).reshape(-1, 3)


class TrainingLoss:
    """Training loss of ``InitializedNIQI`` without diagnostics, evaluated on one GPU.

    Subclasses change only where the point-wise work runs (`evaluate_points`).
    """

    def __init__(self, niqi: ModuleType, trainer: object) -> None:
        """Prepare the compiled motion network.

        Parameters
        ----------
        niqi
            the loaded trainer module.
        trainer
            the initialized ``InitializedNIQI`` instance.
        """
        if not (trainer.csm_model.norm and trainer.csm_model.sample_noise > 0):
            raise ValueError('expected normalized coil maps with input jitter')
        self.niqi = niqi
        self.trainer = trainer
        self.device = trainer.parameter_model.net.params.device
        self.motion = trainer.unwrapped_motion_model
        # one graph per device and per Parameter/Tensor weight type
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
        self.compiled_motion = torch.compile(factorized_motion, fullgraph=True, dynamic=False)
        self.buffers = self.motion_buffers(self.device)
        self.permutations: dict[tuple[torch.device, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.static_parameters = [*trainer.parameter_model.parameters(), *trainer.csm_model.parameters()]

    @staticmethod
    def device_count() -> int:
        """Return the number of GPUs used."""
        return 1

    def motion_buffers(self, device: torch.device) -> list[torch.Tensor]:
        """Return the constant buffers of the motion network on `device`."""
        motion = self.motion
        buffers = [motion.encoding_x.frequencies, motion.harmonics, motion.reference_features,
                   motion.reference_phase, motion.alpha]  # fmt: skip
        return [buffer.to(device) for buffer in buffers]

    def master_weights(self) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        """Return the trainable tensors used by `evaluate_chunk`."""
        mlp = self.motion.mlp
        return {
            'motion': [mlp[0].weight, mlp[0].bias, mlp[2].weight, mlp[2].bias, mlp[4].weight],
            'parameter': self.trainer.parameter_model.net.params,
            'coil': self.trainer.csm_model.net.params,
            'coil_bias': self.trainer.csm_model.bias,
        }

    def coil_permutation(self, device: torch.device, n_points: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a fixed random permutation of the coil-network inputs and its inverse.

        Shuffling the points reduces atomic-add contention in the coarse coil grid. A private generator leaves the
        global random stream unchanged.
        """
        if (device, n_points) not in self.permutations:
            generator = torch.Generator(device=device).manual_seed(COIL_PERMUTATION_SEED)
            permutation = torch.randperm(n_points, generator=generator, device=device)
            inverse = torch.empty_like(permutation)
            inverse[permutation] = torch.arange(n_points, device=device)
            self.permutations[device, n_points] = (permutation, inverse)
        return self.permutations[device, n_points]

    def evaluate_chunk(
        self,
        device: torch.device,
        weights: dict[str, torch.Tensor | list[torch.Tensor]],
        buffers: list[torch.Tensor],
        parameter_network: Network,
        coil_network: Network,
        coordinates: torch.Tensor,
        coil_coordinates: torch.Tensor,
        readout_phase: torch.Tensor,
        inversion_time: torch.Tensor,
        n_mc: int,
        need_prior: bool,
        need_motion_norm: bool,
    ) -> dict[str, torch.Tensor]:
        """Predict whole readouts on one device.

        Parameters
        ----------
        device
            device of all tensors and networks below.
        weights
            ``'motion'`` (MLP weights in `factorized_motion` order), ``'parameter'`` and ``'coil'`` (tiny-cuda-nn
            weights) and ``'coil_bias'``, from `master_weights` or copies of it.
        buffers
            motion-network buffers from `motion_buffers`; the first entry holds the Fourier feature frequencies.
        parameter_network, coil_network
            map coordinates of shape ``(points, 3)`` to raw parameters or coil components.
        coordinates
            sampled points of whole readouts, shape ``(readouts * n_mc, 3)``.
        coil_coordinates
            the same points with the coil jitter added.
        readout_phase, inversion_time
            per-readout cardiac phase and inversion time, shape ``(readouts, 1)``.
        n_mc
            Monte Carlo samples per readout.
        need_prior, need_motion_norm
            whether to return the partial sums for the coil prior and for the logged motion norm.

        Returns
        -------
            ``'predicted'`` readouts ``(readouts, coils)``, detached motion-``'corrected'`` coordinates and, if
            requested, ``'prior_imaginary_sum'``, ``'prior_negative_real_sum'`` and ``'motion_norm_sum'``.
        """
        motion = self.compiled_motion(coordinates @ buffers[0], readout_phase, *weights['motion'], *buffers[1:])
        corrected = coordinates + motion
        parameters = parameter_network(corrected)
        permutation, inverse = self.coil_permutation(device, coil_coordinates.shape[0])
        coils = coil_network(coil_coordinates[permutation])[inverse] + weights['coil_bias']
        coils = coils * torch.sqrt((coils**2).sum(-1, keepdim=True) + 1e-3).reciprocal()
        coils = coils.reshape(-1, n_mc, coils.shape[-1] // 2, 2)
        signal = self.trainer.signal_model(parameters.reshape(-1, n_mc, parameters.shape[-1]), inversion_time)
        predicted = (torch.view_as_complex(signal)[..., None] * torch.view_as_complex(coils)).mean(-2)
        result = {'predicted': predicted, 'corrected': corrected.detach()}
        if need_motion_norm:
            result['motion_norm_sum'] = motion.detach().norm(dim=-1).sum()
        if need_prior:
            result['prior_imaginary_sum'] = coils[..., 1].square().sum()
            result['prior_negative_real_sum'] = F.relu(-coils[..., 0]).square().sum()
        return result

    def evaluate_points(
        self,
        coordinates: torch.Tensor,
        coil_coordinates: torch.Tensor,
        readout_phase: torch.Tensor,
        inversion_time: torch.Tensor,
        n_mc: int,
        need_prior: bool,
        need_motion_norm: bool,
    ) -> list[dict[str, torch.Tensor]]:
        """Evaluate all points on this GPU; returns one chunk."""
        trainer = self.trainer
        chunk = self.evaluate_chunk(
            self.device, self.master_weights(), self.buffers, trainer.parameter_model, trainer.csm_model.net,
            coordinates, coil_coordinates, readout_phase, inversion_time, n_mc, need_prior, need_motion_norm,
        )  # fmt: skip
        return [chunk]

    def corrected_at(self, chunks: list[dict[str, torch.Tensor]], indices: torch.Tensor) -> torch.Tensor:
        """Gather motion-corrected coordinates by global point index."""
        return chunks[0]['corrected'][indices]

    def __call__(self, step: int, diagnostics: bool = False) -> tuple[torch.Tensor, dict]:  # noqa: ARG002
        """Return the loss and logged values for one training step (``InitializedNIQI.training_loss``)."""
        trainer = self.trainer
        training, loss_settings = trainer.training_settings, trainer.loss_settings
        frozen = step < training['motion_only_steps']
        # the trainer discards static-field weight gradients during motion-only steps; skip computing them
        for parameter in self.static_parameters:
            parameter.requires_grad_(not frozen)
        affine = step >= training['geometry_start_step']
        measured, coordinates, shape, inversion_time, wall_time, cardiac_phase = trainer.measurement_sampler(
            enable_geometry=affine
        )
        batch_size, n_readout, n_mc = shape[:3]
        n_points = coordinates.shape[0]
        need_prior = step < loss_settings['csm_prior_end_step'] and not frozen
        need_motion_norm = step % 10 == 0 or step == training['steps'] - 1
        # same draw, at the same position in the random stream, as the jitter in CSMNet.forward
        coil_coordinates = coordinates + torch.randn_like(coordinates) * trainer.csm_model.sample_noise
        n_readouts = batch_size * n_readout
        readout_phase = cardiac_phase.reshape(n_readouts, n_mc, 1)[:, 0].contiguous()
        readout_inversion_time = inversion_time.expand(batch_size, n_readout, 1).reshape(n_readouts, 1)
        chunks = self.evaluate_points(
            coordinates, coil_coordinates, readout_phase, readout_inversion_time, n_mc, need_prior, need_motion_norm
        )

        def total(key: str) -> torch.Tensor:
            return sum(chunk[key].to(self.device) for chunk in chunks)

        predicted = torch.cat([chunk['predicted'].to(self.device) for chunk in chunks]).reshape(measured.shape)
        data_loss = F.mse_loss(torch.view_as_real(measured), torch.view_as_real(predicted))
        loss = data_loss
        if frozen:
            phase = 'motion_only'
        else:
            phase = 'joint_static_motion_affine' if affine else 'joint_static_motion'
        values = {'iteration': trainer.iteration, 'phase': phase, 'losses/data_consistency': data_loss.detach()}
        if need_motion_norm:
            values['motion_norm'] = total('motion_norm_sum') / n_points
        if need_prior:
            start, end = loss_settings['csm_phase_prior_start'], loss_settings['csm_phase_prior_end']
            weight = start + (end - start) * step / max(loss_settings['csm_prior_end_step'] - 1, 1)
            n_values = n_points * trainer.csm_settings['n_coils']
            prior = total('prior_imaginary_sum') / n_values
            prior = prior + loss_settings['csm_negative_real_scale'] * total('prior_negative_real_sum') / n_values
            loss = loss + weight * prior
            values.update({'losses/csm_phase_prior': prior.detach(), 'weights/csm_prior': weight})
        if not frozen and loss_settings['t1_smooth_fine_scale'] > 0 and step >= loss_settings['t1_smooth_start_step']:
            contribution, smooth_values = self.t1_smoothness(chunks, n_points, step)
            loss = loss + contribution
            values.update(smooth_values)
            values['losses/t1_smooth_fraction_of_data'] = (contribution / data_loss.clamp_min(1e-12)).detach()
        indices = torch.randint(n_points, (2048,), device=self.device)
        motion = self.motion
        jacobian = self.niqi.motion_jacobian_det_loss(
            lambda x, *time: x + motion(x, *time), coordinates[indices], cardiac_phase[indices], wall_time[indices]
        )
        penalty = trainer.motion_settings['motion_jac_scale'] * jacobian
        loss = loss + penalty
        values.update(
            {
                'losses/motion_jacobian': jacobian.detach(),
                'losses/motion_regularization': penalty.detach(),
                'losses/total': loss.detach(),
            }
        )
        return loss, values

    def t1_smoothness(
        self, chunks: list[dict[str, torch.Tensor]], n_points: int, step: int
    ) -> tuple[torch.Tensor, dict]:
        """M0-weighted finite-difference T1 penalty (``InitializedNIQI.t1_smoothness``)."""
        trainer, settings = self.trainer, self.trainer.loss_settings
        ramp = min((step - settings['t1_smooth_start_step'] + 1) / max(settings['t1_smooth_ramp_steps'], 1), 1.0)
        weight = settings['t1_smooth_fine_scale'] * ramp
        indices = torch.randint(n_points, (settings['t1_smooth_samples'],), device=self.device)
        center = self.corrected_at(chunks, indices)
        eps = settings['t1_smooth_fine_eps']
        neighbor = (center + torch.randn_like(center) * eps).clamp(0, 1)
        real_m0, imag_m0, t1_center, _ = trainer.signal_model.split_values(trainer.parameter_model(center))
        _, _, t1_neighbor, _ = trainer.signal_model.split_values(trainer.parameter_model(neighbor))
        gradient = (t1_center - t1_neighbor) / eps
        charbonnier = settings['t1_smooth_charbonnier_eps']
        penalty = (gradient.square() + charbonnier**2).sqrt() - charbonnier
        magnitude = (real_m0.square() + imag_m0.square()).sqrt().detach()
        object_weight = (magnitude / (0.05 * magnitude.amax()).clamp_min(1e-6)).clamp(max=1)
        smoothness = (penalty * object_weight).sum() / object_weight.sum().clamp_min(1)
        contribution = weight * smoothness
        return contribution, {
            'losses/t1_smooth_fine': smoothness.detach(),
            'losses/t1_smooth_fine_weighted': contribution.detach(),
            'weights/t1_smooth_fine': weight,
            'weights/t1_smooth_ramp': ramp,
        }


def motion_video(trainer: object) -> tuple[np.ndarray, np.ndarray, dict]:
    """Render the motion-warped T1 and wire-grid videos exactly as the original W&B logging did.

    The grid is drawn on the motion-corrected scanner coordinates. The cleaned trainer draws it in local plane
    coordinates instead, which gives broken axis-aligned lines.
    """
    size = 100
    coordinates = trainer.make_plane_coordinates((0, 2), size=size, low=0.375, high=0.625).cuda()
    colormap = matplotlib.colormaps['magma']
    t1_frames, grid_frames, displacements = [], [], []
    with torch.no_grad():
        for phase in torch.linspace(0, 1, 50, device=coordinates.device):
            cardiac_phase = (phase - 0.5).expand((*coordinates.shape[:-1], 1))
            wall_time = (3.5 + phase).expand((*coordinates.shape[:-1], 1))
            displacement = trainer.motion_model(coordinates, cardiac_phase, wall_time)
            displacements.append(displacement.cpu())
            corrected = coordinates + displacement
            _, _, t1, _ = trainer.signal_model.split_values(trainer.parameter_model(corrected).reshape(size, size, -1))
            t1_frame = (colormap(((t1.cpu() - 0.2) / 1.3).clamp(0, 1).numpy())[..., :3] * 255).astype(np.uint8)
            grid = (corrected.reshape(size, size, 3)[..., (0, 2)].cpu() - 0.375) / 0.025
            on_grid = ((torch.remainder(grid + 0.5, 1.0) - 0.5).abs() < 0.035).any(dim=-1).numpy()
            grid_frame = (0.35 * t1_frame).astype(np.uint8)
            grid_frame[on_grid] = np.array([0, 220, 255], dtype=np.uint8)
            t1_frames.append(t1_frame)
            grid_frames.append(grid_frame)
    # same statistics as InitializedNIQI.create_motion_t1_video
    displacements = torch.stack(displacements)
    norm = displacements.norm(dim=-1)
    mean_displacement = displacements.mean(dim=0)
    statistics = {
        'motion/video_grid_mean_norm': norm.mean().item(),
        'motion/video_grid_max_norm': norm.max().item(),
        'motion/video_static_component_norm': mean_displacement.norm(dim=-1).mean().item(),
        'motion/video_dynamic_component_norm': (displacements - mean_displacement).norm(dim=-1).mean().item(),
        'motion/video_temporal_std': displacements.std(dim=0, unbiased=False).norm(dim=-1).mean().item(),
        'motion/video_cycle_mismatch': (displacements[0] - displacements[-1]).norm(dim=-1).mean().item(),
    }
    return np.stack(t1_frames).transpose(0, 3, 1, 2), np.stack(grid_frames).transpose(0, 3, 1, 2), statistics


def main(loss_class: type[TrainingLoss] = TrainingLoss, description: str = __doc__) -> None:
    """Run initialization and training; used by the single- and multi-GPU entry points."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--input', '--data', dest='data', type=Path, required=True, help='prepared MR2 file')
    parser.add_argument('--output', type=Path, required=True, help='new directory')
    parser.add_argument('--steps', type=int, default=20000)
    parser.add_argument('--n-mc', type=int, default=1536, help='Monte Carlo samples per readout')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--plot-every', type=int, default=500)
    parser.add_argument('--wandb', choices=['disabled', 'offline', 'online'], default='offline')
    args = parser.parse_args()
    started = time.monotonic()
    if not args.data.is_file():
        parser.error(f'Input file does not exist: {args.data}')
    source = Path(niqi.__file__).resolve()
    settings = niqi.default_settings(seed=args.seed)
    if args.steps <= settings['training_settings']['geometry_start_step'] or args.n_mc < 1 or args.plot_every < 1:
        parser.error('need --steps beyond the geometry start and positive --n-mc and --plot-every')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    for file in (Path(sys.argv[0]).resolve(), Path(__file__).resolve(), source):
        (output / file.name).write_bytes(file.read_bytes())

    torch.set_num_threads(8)
    settings['training_settings'].update(steps=args.steps, plot_every=args.plot_every)
    settings['sampler_settings']['N_mc'] = args.n_mc
    n_gpus = loss_class.device_count()
    settings['logging_settings']['wandb_name'] = f'niqi_{args.steps // 1000}k_mc{args.n_mc}_{n_gpus}gpu_seed{args.seed}'
    settings['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    settings['data_settings'] = {'mr2_file': str(args.data.resolve())}
    settings['execution'] = {'precision': 'highest', 'loss': loss_class.__name__, 'gpus': n_gpus}
    (output / 'settings.json').write_text(json.dumps(settings, indent=2) + '\n')
    initialization_steps = settings['training_settings']['initialization_steps']
    last_iteration = initialization_steps + args.steps - 1

    class Logger(niqi.RunLogger):
        def log(self, values: dict) -> None:
            iteration = int(values.get('iteration', -1))
            if iteration >= 0 and iteration % 10 and iteration not in (initialization_steps - 1, last_iteration):
                return
            keys = [key for key, value in values.items() if torch.is_tensor(value)]
            if keys:  # one device-to-host copy for all scalars
                scalars = torch.stack([values[key].detach().float().reshape(()) for key in keys]).cpu().tolist()
                values = {**values, **dict(zip(keys, scalars, strict=True))}
            super().log(values)

    class Trainer(niqi.InitializedNIQI):
        def save_checkpoint(self, filename: str, phase: str) -> None:
            if filename == 'latest.pt':  # keep one checkpoint per 1000 steps
                filename = f'step_{self.iteration - initialization_steps + 1:06d}.pt'
            super().save_checkpoint(filename, phase)

        def create_motion_t1_video(self, parameter_model: object, motion_model: object) -> tuple:  # noqa: ARG002
            return motion_video(self)

    logger = Logger(output, settings, args.wandb, 'inr', settings['logging_settings']['wandb_name'])
    try:
        trainer = Trainer(settings, args.data, output, logger, compile_models=True)
        torch.set_float32_matmul_precision('highest')
        if any(network.dtype != torch.float32 for network in (trainer.parameter_model.net, trainer.csm_model.net)):
            raise RuntimeError('tiny-cuda-nn networks are not float32; use the FP32 build')
        trainer.initialize()
        initialized = time.monotonic()
        trainer.measurement_sampler = TensorSampler(
            trainer.measurement_sampler, niqi.sample_balanced_integers, niqi.unsqueeze_right
        )
        trainer.motion_model = trainer.unwrapped_motion_model  # plots use the uncompiled network
        trainer.training_loss = loss_class(niqi, trainer)
        trainer.train()
        timings = {
            **trainer.timings,
            'initialization_including_startup_seconds': initialized - started,
            'total_seconds': time.monotonic() - started,
        }
        (output / 'timings_wall.json').write_text(json.dumps(timings, indent=2) + '\n')
    except BaseException:
        logger.close(exit_code=1)
        raise
    logger.close()


if __name__ == '__main__':
    main()
