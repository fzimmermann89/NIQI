"""NIQI fields, classical initialization, forward model and optimization."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import gc

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mr2
import numpy as np
import torch
from einops import rearrange
from mr2.data import KData
from mr2.utils import unsqueeze_right
from torch import nn
from tqdm import tqdm


def default_settings(recipe="delayed-affine", seed=1):
    """Configure initialization and training. T1 is measured in seconds."""
    training_settings = dict(
        seed=seed,
        initialization_steps=500,
        steps=20000,
        motion_only_steps=1000,
        geometry_start_step=5000,
        plot_every=500,
    )
    initialization_settings = dict(
        volume_resolution=480,
        n_dynamics=24,
        csm_spokes=200,
        csm_lowres_size=240,
        csm_smoothing_width=21,
        csm_iterations=10,
        slice_profile_scale=1.0,
        parameter_object_threshold=0.03,
        dictionary_batch_size=32768,
        dictionary_lncosalphatr_values=100,
        dictionary_t1_values=150,
        image_reconstruction_iterations=4,
        image_reconstruction_regularization_weight=1e-6,
        diastole_phase_min=0.6,
        samples_per_step=8192 * 2,
        parameter_loss_scale=1.0,
        csm_loss_scale=1.0,
        max_lr=1e-3,
    )

    logging_settings = dict(
        wandb_project="inr",
        wandb_entity=None,
        wandb_name="niqi_initialized_delayed_affine",
        scalar_every=10,
    )

    parameter_enc = {
        "otype": "Grid",
        "type": "Hash",
        "n_levels": 14,
        "n_features_per_level": 2,
        "log2_hashmap_size": 18,
        "base_resolution": 6,
        "per_level_scale": 1.4,
        "interpolation": "Linear",
    }
    parameter_net = {
        "otype": "FullyFusedMLP",
        "activation": "LeakyReLU",
        "output_activation": "None",
        "n_neurons": 128,
        "n_hidden_layers": 2,
    }
    parameter_opt_settings = dict(
        weight_decay=0.0,
        eps=1e-10,
        max_lr=3e-3,
        pct_start=0.1,
        div_factor=30,
        final_div_factor=30,
        base_momentum=0.9,
        max_momentum=0.99,
        grad_accum=2,
    )

    csm_enc = {
        "otype": "Grid",
        "type": "Hash",
        "n_levels": 4,
        "n_features_per_level": 4,
        "log2_hashmap_size": 15,
        "base_resolution": 4,
        "per_level_scale": 1.8,
        "interpolation": "Smoothstep",
    }
    csm_net = {
        "otype": "FullyFusedMLP",
        "activation": "LeakyReLU",
        "output_activation": "None",
        "n_neurons": 128,
        "n_hidden_layers": 1,
    }
    csm_opt_settings = dict(
        eps=1e-10,
        weight_decay=1e-1,
        max_lr=1e-3,
        pct_start=0.05,
        div_factor=50,
        final_div_factor=80,
        base_momentum=0.95,
        max_momentum=0.99,
        grad_accum=4,
    )
    sampler_settings = dict(
        batch_size=6,
        N_mc=1536,
        fov=0.640,
        slice_sigma=0.0017,
        k_scale=3e3,
        fjitter_scale=0.1,
        pjitter_scale=1.0,
    )

    motion_model_settings = dict(
        scalex=5,
        hidden=192,
        x_mapping=128,
        n_harmonics=6,
        alpha=0.01,
        reference_phase=0.75,
        final_layer_std=1e-3,
    )
    motion_opt_settings = dict(
        eps=1e-10,
        betas=(0.99, 0.999),
        max_lr=1e-3,
        pct_start=0.1,
        anneal_strategy="cos",
        div_factor=30,
        final_div_factor=1e2,
        cycle_momentum=False,
        weight_decay=0.0,
        grad_accum=4,
    )
    motion_settings = dict(
        model=motion_model_settings,
        optimizer=motion_opt_settings,
        motion_jac_scale=1e-6,
    )

    geometry_opt_settings = dict(
        eps=1e-9,
        betas=(0.95, 0.9995),
        max_lr=1e-5,
        pct_start=0.2,
        anneal_strategy="cos",
        div_factor=50,
        final_div_factor=1e2,
        cycle_momentum=False,
        weight_decay=1e-2,
        grad_accum=4,
    )

    parameter_settings = dict(
        n_parameters=4,
        optimizer=parameter_opt_settings,
        encoding=parameter_enc,
        network=parameter_net,
    )
    csm_settings = dict(
        n_coils=8,
        optimizer=csm_opt_settings,
        sample_noise=0.001,
        network=csm_net,
        encoding=csm_enc,
    )
    loss_settings = dict(
        csm_prior_end_step=3200,
        csm_negative_real_scale=0.1,
        csm_phase_prior_start=1e-4,
        csm_phase_prior_end=1e-6,
        t1_smooth_start_step=5000,
        t1_smooth_ramp_steps=3000,
        t1_smooth_fine_scale=1.5e-9,
        t1_smooth_samples=8192,
        t1_smooth_fine_eps=0.0010416666666666669,
        t1_smooth_charbonnier_eps=1.0,
        t1_smooth_sampling="current_batch_m0_weighted",
    )

    if recipe == "standard":
        loss_settings["t1_smooth_fine_scale"] = 1e-9
        training_settings["geometry_start_step"] = 1000
        logging_settings["wandb_name"] = "niqi_initialized_standard"
    elif recipe != "delayed-affine":
        raise ValueError(f"Unknown recipe: {recipe}")
    return dict(
        recipe=recipe,
        training_settings=training_settings,
        initialization_settings=initialization_settings,
        logging_settings=logging_settings,
        sampler_settings=sampler_settings,
        parameter_settings=parameter_settings,
        csm_settings=csm_settings,
        motion_settings=motion_settings,
        geometry_opt_settings=geometry_opt_settings,
        loss_settings=loss_settings,
    )


def make_oriented_plane_coordinates(
    orientation, local_axes=(1, 2), size=200, low=0.25, high=0.75
):
    """Create normalized coordinates in a plane with a specified orientation."""
    coordinate_range = torch.linspace(low, high, size)
    row, col = torch.meshgrid(coordinate_range, coordinate_range, indexing="ij")
    local = torch.full((size, size, 3), 0.5)
    local[..., local_axes[0]] = row
    local[..., local_axes[1]] = col
    local = (local.reshape(-1, 3) - 0.5) * 2**0.5
    return orientation(local) / 2**0.5 + 0.5


class ParameterNet(nn.Module):
    """Represent spatial quantitative parameter fields."""

    def __init__(self, enc_spatial_settings, net_config, n_param=4):
        import tinycudann

        super().__init__()
        self.net = tinycudann.NetworkWithInputEncoding(
            n_input_dims=3,
            n_output_dims=n_param,
            encoding_config=enc_spatial_settings,
            network_config=net_config,
        )
        self.forward = self.net.forward


class CSMNet(nn.Module):
    """Represent normalized complex coil sensitivity fields."""

    def __init__(
        self, enc_spatial_settings, net_config, n_coils=32, norm=True, sample_noise=0.05
    ):
        import tinycudann

        super().__init__()
        self.norm = norm
        self.net = tinycudann.NetworkWithInputEncoding(
            n_input_dims=3,
            n_output_dims=n_coils * 2,
            encoding_config=enc_spatial_settings,
            network_config=net_config,
        )
        self.sample_noise = sample_noise
        self.bias = nn.Parameter(torch.zeros(n_coils * 2))
        with torch.no_grad():
            self.bias.data[:] = 0.001
            self.bias.data[0::2] = 0.005
            self.bias.data[0] = 0.01

    def forward(self, coordinates):
        """Evaluate coil sensitivities at normalized spatial coordinates."""
        if self.training and self.sample_noise > 0:
            coordinates = (
                coordinates + torch.randn_like(coordinates) * self.sample_noise
            )
        components = self.net.forward(coordinates) + self.bias
        if self.norm:
            inverse_norm = torch.sqrt(
                (components**2).sum(-1, keepdim=True) + 1e-3
            ).reciprocal()
            components = components * inverse_norm
        return rearrange(components, "... (coil complex)-> ... coil complex", complex=2)


def sample_balanced_integers(population_size: int, batch_size: int, device=None):
    """Sample indices while balancing repeated values within a batch."""
    if batch_size < 2:
        return torch.randint(high=population_size, size=(batch_size,), device=device)
    repeats, remainder = divmod(batch_size, population_size)
    candidates = torch.cat(
        (
            torch.arange(population_size, device=device).repeat(repeats),
            torch.randperm(population_size, device=device)[:remainder],
        )
    )
    return candidates[torch.randperm(batch_size, device=device)]


class MeasurementSampler(nn.Module):
    """Sample measured readouts and their corresponding spatial coordinates."""

    def __init__(
        self,
        kdata,
        batch_size: int,
        N_mc: int,
        fov: float,
        slice_sigma: float,
        pjitter_scale: float,
        fjitter_scale: float,
        k_scale: float,
    ):
        super().__init__()
        kdata = kdata.cuda()
        acq_info = kdata.header.acq_info
        n_rotations, n_stacks, n_slices = kdata.data.shape[:3]
        kdata.data = torch.fft.fftshift(
            torch.fft.ifft(torch.fft.ifftshift(kdata.data * k_scale, dim=-1), dim=-1),
            dim=-1,
        )
        kdata.data = kdata.data.to(torch.complex64)
        self.data = kdata
        self.batch_size = batch_size
        self.N_mc = N_mc
        device = self.data.data.device
        self.n_rotations = n_rotations
        self.n_stacks = n_stacks
        self.n_slices = n_slices
        position = torch.stack(acq_info.position.zyx, dim=-1)
        position = position.expand(n_rotations, n_stacks, n_slices, 1, 1, 1, 1, 3)
        self.position_mean = (
            position.reshape(n_rotations * n_stacks * n_slices, 3).mean(0).float()
        )
        self.pos_adj = torch.nn.Parameter(
            torch.zeros(n_rotations, n_stacks, 3, device=device)
        )
        self.affine_adj = torch.nn.Parameter(
            torch.zeros(n_rotations, n_stacks, 3, 3, device=device)
        )
        self.fov = fov
        self.slice_sigma = slice_sigma
        self.fjitter_scale = fjitter_scale
        self.pjitter_scale = pjitter_scale

    def forward(self, enable_geometry: bool = True):
        """Draw a mini-batch of readouts and Monte Carlo integration points."""
        _, _, _, _, _, n_spokes, n_readout = self.data.data.shape
        batch_size, n_mc = self.batch_size, self.N_mc
        device = self.data.data.device
        rotation_index = sample_balanced_integers(
            self.n_rotations, batch_size, device=device
        )
        stack_index = sample_balanced_integers(self.n_stacks, batch_size, device=device)
        in_stack_slice = torch.randint(
            0, high=self.n_slices, size=(batch_size,), device=device
        )
        spoke_index = torch.randint(0, high=n_spokes, size=(batch_size,), device=device)
        readout_jitter = (
            torch.rand(batch_size, n_readout, device=device) - 0.5
        ) * self.fjitter_scale
        readout_coordinate = (
            (torch.arange(n_readout, device=device)[None, :] + readout_jitter)
            / n_readout
            - 0.5
        )[..., None]
        projection_jitter = (
            torch.rand(batch_size, n_readout, n_mc, device=device) - 0.5
        ) * self.pjitter_scale
        projection_coordinate = (
            torch.arange(n_mc, device=device)[None, None, :] + projection_jitter
        ) / n_mc - 0.5
        spoke_angle = unsqueeze_right(spoke_index.double(), 2) * (np.pi * 0.618034)
        cos_angle = torch.cos(spoke_angle).float()
        sin_angle = torch.sin(spoke_angle).float()
        x = projection_coordinate * cos_angle + readout_coordinate * sin_angle
        y = -projection_coordinate * sin_angle + readout_coordinate * cos_angle
        z = (torch.randn(batch_size, n_readout, n_mc, device=device)) * (
            self.slice_sigma / self.fov
        )
        coordinates = torch.stack((z, x, y), dim=-1)
        selected = self.data[
            rotation_index, stack_index, in_stack_slice, :, 0, spoke_index
        ]
        acquisition_info = selected.header.acq_info
        orientation = acquisition_info.orientation.reshape(-1, 1, 1)
        slice_position = (
            torch.stack(acquisition_info.position.zyx, dim=-1).reshape(-1, 3).float()
        )
        slice_position = (slice_position - self.position_mean) / self.fov
        coordinates = orientation(coordinates) + slice_position[:, None, None]
        if enable_geometry:
            coordinates = coordinates + 0.5 * torch.einsum(
                "bfai,bji->bfaj",
                coordinates,
                self.affine_adj[rotation_index, stack_index, ...],
            )
            coordinates = (
                coordinates
                + self.pos_adj[rotation_index, stack_index, ...][:, None, None]
            )
        coordinates = coordinates / 2**0.5 + 0.5
        measured_readout = selected.data[:, 0, 0, 0, :, 0, 0, :].movedim(1, -1)
        sample_shape = (*coordinates.shape[:-1], -1)
        coordinates = coordinates.flatten(end_dim=-2)
        inversion_time = unsqueeze_right(
            acquisition_info.user.float1.reshape(-1).float(), 2
        )
        wall_time = unsqueeze_right(acquisition_info.user.float2.reshape(-1).float(), 3)
        wall_time = wall_time.broadcast_to(sample_shape).flatten(end_dim=-2)
        cardiac_phase = unsqueeze_right(
            acquisition_info.user.float0.reshape(-1).float(), 3
        )
        cardiac_phase = (
            cardiac_phase.broadcast_to(sample_shape).flatten(end_dim=-2).remainder(1.0)
            - 0.5
        )
        return (
            measured_readout,
            coordinates,
            sample_shape,
            inversion_time,
            wall_time,
            cardiac_phase,
        )


def t1_from_raw_t1(raw_t1):
    return 0.15 + (3.0 - 0.15) * torch.sigmoid(raw_t1 - 1.5)


def raw_t1_from_t1(t1):
    """Convert physical T1 values to the raw network parameterization."""
    x = ((t1 - 0.15) / (3.0 - 0.15)).clamp(1e-6, 1 - 1e-6)
    return torch.logit(x) + 1.5


def lncosalphatr_from_raw_lncosalphatr(raw_lncosalphatr):
    return 2 * torch.tanh(raw_lncosalphatr) - 2.2


def raw_lncosalphatr_from_lncosalphatr(log_cos_alpha_over_tr):
    """Convert log-cos-alpha/TR values to raw network parameters."""
    return torch.atanh(((log_cos_alpha_over_tr + 2.2) / 2).clamp(-0.999, 0.999))


class T1Inversion(nn.Module):
    """Map quantitative parameters and inversion time to complex signal."""

    def forward(self, x, inversion_times):
        real_m0, imag_m0, t1, log_cos_alpha_over_tr = self.split_values(x)
        apparent_r1 = t1.reciprocal() - log_cos_alpha_over_tr
        steady_state_scale = (apparent_r1 * t1).reciprocal()
        inversion_signal = steady_state_scale - (steady_state_scale + 1) * torch.exp(
            -inversion_times * apparent_r1
        )
        return torch.stack((real_m0 * inversion_signal, imag_m0 * inversion_signal), -1)

    def split_values(self, x):
        """Convert unconstrained network outputs to physical parameter values."""
        real_m, imag_m, raw_t1, lncosalpha_raw = x.unbind(-1)
        t1 = t1_from_raw_t1(raw_t1)
        lncosalphatr = lncosalphatr_from_raw_lncosalphatr(lncosalpha_raw)
        return real_m, 0.5 * imag_m, t1, lncosalphatr


def pack_parameters(complex_m0, t1, lncosalphatr):
    """Pack fitted values in the same order as ParameterNet outputs."""
    raw_t1 = raw_t1_from_t1(t1)
    raw_lncosalphatr = raw_lncosalphatr_from_lncosalphatr(lncosalphatr)
    tensors = torch.broadcast_tensors(
        complex_m0.real, 2 * complex_m0.imag, raw_t1, raw_lncosalphatr
    )
    return torch.stack(tensors, dim=-1)


class GaussianFourierFeatures(torch.nn.Module):
    def __init__(self, num_input_channels, mapping_size=256, scale=10):
        super().__init__()
        frequencies = (
            torch.randn((num_input_channels, mapping_size)) * scale * 2 * np.pi
        )
        self.register_buffer("frequencies", frequencies)

    def forward(self, x):
        projected = torch.matmul(x, self.frequencies)
        return torch.cat([torch.sin(projected), torch.cos(projected)], dim=-1)


class MotionNet(torch.nn.Module):
    def __init__(
        self,
        scalex=5,
        hidden=192,
        x_mapping=128,
        n_harmonics=6,
        alpha=0.01,
        reference_phase=0.75,
        final_layer_std=1e-3,
    ):
        super().__init__()
        self.encoding_x = GaussianFourierFeatures(
            3, mapping_size=x_mapping, scale=scalex
        )
        n_temporal_features = 2 * n_harmonics
        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(2 * x_mapping + n_temporal_features, hidden),
            torch.nn.LeakyReLU(inplace=True),
            torch.nn.Linear(hidden, hidden),
            torch.nn.LeakyReLU(inplace=True),
            torch.nn.Linear(hidden, 3, bias=False),
        )
        torch.nn.init.normal_(self.mlp[-1].weight, std=final_layer_std)
        harmonics = torch.arange(1, n_harmonics + 1, dtype=torch.float32)
        reference_angle = 2 * math.pi * reference_phase * harmonics
        self.register_buffer("harmonics", harmonics)
        self.register_buffer(
            "reference_features",
            torch.cat((reference_angle.sin(), reference_angle.cos())),
        )
        self.register_buffer("reference_phase", torch.tensor(reference_phase))
        self.register_buffer("alpha", torch.tensor(alpha))

    def temporal_features(self, cardiac_phase):
        phase = (cardiac_phase + 0.5).remainder(1.0)
        angle = 2 * math.pi * phase * self.harmonics
        return torch.cat((angle.sin(), angle.cos()), dim=-1)

    def forward(self, coordinates, cardiac_phase, wall_time):
        temporal_delta = self.temporal_features(cardiac_phase) - self.reference_features
        raw_motion = self.mlp(
            torch.cat((self.encoding_x(coordinates), temporal_delta), dim=-1)
        )
        phase = (cardiac_phase + 0.5).remainder(1.0)
        reference_gate = 0.5 * (
            1 - torch.cos(2 * math.pi * (phase - self.reference_phase))
        )
        return self.alpha * reference_gate * raw_motion


def motion_jacobian_det_loss(model, coordinates, cardiac_phase, wall_time):
    """Penalize local volume changes in the motion transformation."""
    return torch.vmap(
        lambda *args: (torch.func.jacfwd(model)(*args).det() - 1).square()
    )(coordinates, cardiac_phase, wall_time).mean()


def sample_volume_at_coordinates(volume, coordinates):
    """Trilinearly sample a `(z, y, x)` volume at normalized `(z, y, x)` points."""
    side_length = int(coordinates.shape[0] ** 0.5)
    grid = (2 * coordinates.reshape(side_length, side_length, 3) - 1).flip(-1)
    sampled = nn.functional.grid_sample(
        volume[None, None],
        grid[None, None],
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return sampled[0, 0, 0]


class OptimizerGroup:
    """AdamW + OneCycleLR; advance the schedule only on actual updates."""

    def __init__(self, settings, parameters, active_steps):
        self.accumulation = settings.get("grad_accum", 1)
        self.pending = 0
        kwargs = {
            k: settings[k] for k in ("betas", "eps", "weight_decay") if k in settings
        }
        self.optimizer = torch.optim.AdamW(parameters, lr=settings["max_lr"], **kwargs)
        schedule_keys = (
            "pct_start",
            "div_factor",
            "final_div_factor",
            "base_momentum",
            "max_momentum",
            "anneal_strategy",
            "cycle_momentum",
        )
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=settings["max_lr"],
            total_steps=math.ceil(active_steps / self.accumulation),
            **{k: settings[k] for k in schedule_keys if k in settings},
        )
        self.reset()

    def reset(self):
        self.optimizer.zero_grad(set_to_none=True)
        self.pending = 0

    def step(self):
        self.pending += 1
        if self.pending < self.accumulation:
            return
        if self.accumulation > 1:
            for group in self.optimizer.param_groups:
                for parameter in group["params"]:
                    if parameter.grad is not None:
                        parameter.grad.div_(self.accumulation)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.pending = 0
        self.scheduler.step()


def scalar(value):
    return value.detach().item() if torch.is_tensor(value) else value


class RunLogger:
    """Save local scalars/media and optionally mirror them to W&B."""

    def __init__(self, output, settings, mode, project, name):
        self.output = output
        self.run = None
        self.wandb = None
        self.scalars = (output / "scalars.jsonl").open("x", buffering=1)
        self.started = time.monotonic()
        if mode != "disabled":
            import wandb

            self.wandb = wandb
            wandb.require("legacy-service")
            self.run = wandb.init(
                project=project, name=name, mode=mode, config=settings, dir=str(output)
            )
            wandb.define_metric("iteration")
            wandb.define_metric("*", step_metric="iteration")

    def log(self, values):
        values = {**values, "runtime_seconds": time.monotonic() - self.started}
        self.scalars.write(json.dumps(values) + "\n")
        if self.run is not None:
            self.run.log(values)

    def figure(self, name, figure, iteration):
        folder = self.output / "figures"
        folder.mkdir(exist_ok=True)
        path = folder / f"{iteration:06d}_{name}.png"
        figure.savefig(path, dpi=100)
        if self.run is not None:
            self.run.log(
                {"iteration": iteration, "plots/" + name: self.wandb.Image(figure)}
            )
        plt.close(figure)

    def video(self, name, frames, iteration):
        folder = self.output / "videos"
        folder.mkdir(exist_ok=True)
        from PIL import Image

        images = [Image.fromarray(frame.transpose(1, 2, 0)) for frame in frames]
        images[0].save(
            folder / f"{iteration:06d}_{name}.gif",
            save_all=True,
            append_images=images[1:],
            duration=50,
            loop=0,
        )
        if self.run is not None:
            self.run.log(
                {
                    "iteration": iteration,
                    "videos/" + name: self.wandb.Video(frames, fps=20, format="mp4"),
                }
            )

    def close(self, exit_code=0):
        self.scalars.close()
        if self.run is not None:
            self.run.finish(exit_code=exit_code)


class InitializedNIQI:
    """Own the acquisition, models, initialization targets, and training state."""

    def __init__(self, settings, data_path, output, logger, compile_models=True):
        self.settings = settings
        for key, value in settings.items():
            if key.endswith("_settings"):
                setattr(self, key, value)
        self.data_path = data_path
        self.output = output
        self.logger = logger
        self.source_sha256 = (
            settings.get("source_sha256")
            or hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        )
        torch.manual_seed(self.training_settings["seed"])
        torch.set_float32_matmul_precision("high")
        self.mr2_kdata = KData.from_mr2(data_path)
        self.reference_orientation = self.mr2_kdata[
            0, 0, 0, 0, 0
        ].header.acq_info.orientation.reshape(-1)[0]
        # Construction order determines the initial weights for a given seed.
        self.parameter_model = ParameterNet(
            self.parameter_settings["encoding"],
            self.parameter_settings["network"],
            self.parameter_settings["n_parameters"],
        ).cuda()
        self.csm_model = CSMNet(
            self.csm_settings["encoding"],
            self.csm_settings["network"],
            n_coils=self.csm_settings["n_coils"],
            sample_noise=self.csm_settings["sample_noise"],
        ).cuda()
        self.measurement_sampler = MeasurementSampler(
            self.mr2_kdata, **self.sampler_settings
        )
        signal_model = T1Inversion()
        self.signal_model = (
            torch.compile(signal_model) if compile_models else signal_model
        )
        motion_model = MotionNet(**self.motion_settings["model"]).cuda()
        self.motion_model = (
            torch.compile(motion_model) if compile_models else motion_model
        )
        self.unwrapped_motion_model = motion_model
        self.iteration = -1
        self.timings = {}

    @contextlib.contextmanager
    def plotting(self):
        """Keep logging from consuming the training RNG or jittering coil maps."""
        models = (self.parameter_model, self.csm_model, self.motion_model)
        modes = [model.training for model in models]
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            try:
                for model in models:
                    model.eval()
                with torch.no_grad():
                    yield
            finally:
                for model, mode in zip(models, modes, strict=True):
                    model.train(mode)

    def estimate_initialization_csm(self, kdata, projection):
        """Backproject coil images and estimate one consistent 3D CSM field."""
        calibration_data = kdata[..., -self.initialization_settings["csm_spokes"] :, :]
        direct_reconstruction = mr2.algorithms.reconstruction.DirectReconstruction(
            calibration_data, csm=None
        )
        coil_images = direct_reconstruction(calibration_data)
        expected_shape = (kdata.header.recon_matrix.y, kdata.header.recon_matrix.x)
        if coil_images.data.shape[-2:] != expected_shape:
            raise ValueError(
                f"Classical coil images have shape {coil_images.data.shape[-2:]}, "
                f"but the projection expects {expected_shape}"
            )
        (coil_volume,) = projection.H(coil_images.data.cuda())
        csm_estimator = mr2.utils.apply_lowres(
            lambda x: mr2.algorithms.csm.inati(
                x,
                smoothing_width=self.initialization_settings["csm_smoothing_width"],
                n_iterations=self.initialization_settings["csm_iterations"],
                extrapolate=True,
            ),
            size=(
                self.initialization_settings["csm_lowres_size"],
                self.initialization_settings["csm_lowres_size"],
                self.initialization_settings["csm_lowres_size"],
            ),
            dim=(-3, -2, -1),
        )
        csm_volume = csm_estimator(coil_volume[None])
        csm_volume = torch.nn.functional.normalize(csm_volume, p=2, dim=-4, eps=1e-09)
        (csm_slices,) = projection(csm_volume)
        csm_slices = csm_slices.squeeze(-5)
        return (mr2.data.CsmData(csm_slices.cpu(), coil_images.header), csm_volume)

    def dictionary_match_initialization(self, inversion_times, dynamic_images):
        """Fit the INR signal model slicewise using only diastolic dynamics."""

        def initialization_signal_model(complex_m0, t1, lncosalphatr):
            raw_parameters = pack_parameters(complex_m0, t1, lncosalphatr)
            ti = unsqueeze_right(
                inversion_times.cuda(), raw_parameters.ndim - inversion_times.ndim
            )
            return (torch.view_as_complex(self.signal_model(raw_parameters, ti)),)

        dictionary = mr2.operators.DictionaryMatchOp(
            initialization_signal_model,
            index_of_scaling_parameter=0,
            batch_size=self.initialization_settings["dictionary_batch_size"],
        )
        t1_values = torch.logspace(
            *torch.log10(torch.tensor([0.2, 3], device="cuda")),
            self.initialization_settings["dictionary_t1_values"],
            device="cuda",
        )
        lncosalphatr_values = torch.linspace(
            -4.19,
            -0.21,
            self.initialization_settings["dictionary_lncosalphatr_values"],
            device="cuda",
        )
        dictionary.append(
            torch.tensor(1.0 + 0j, device="cuda"),
            t1_values[:, None],
            lncosalphatr_values[None, :],
        )
        return pack_parameters(*dictionary(dynamic_images.cuda()))

    def reconstruct_initialization_targets(self, kdata, reference_orientation):
        """Create normalized 3D parameter and CSM targets from slicewise fits."""
        print("Building classical initialization targets")
        position = kdata.header.acq_info.position
        rotation = kdata.header.acq_info.orientation
        position = position - position.apply(torch.mean)
        position = rotation(position, inverse=True)
        # Header components can retain different singleton dimensions. Expand
        # before squeezing so rotation, stack and slice axes remain aligned.
        position = position.apply(lambda component: component.expand(position.shape))
        rotation = rotation[:1].inv() @ rotation
        volume_resolution = self.initialization_settings["volume_resolution"]
        resolution = (kdata.header.recon_fov / kdata.header.recon_matrix).x
        slice_shift = position.z.squeeze() / resolution
        slice_thickness = kdata.header.recon_fov.z / resolution
        slice_profile = mr2.utils.slice_profiles.SliceSmoothedRectangular(
            fwhm_gauss=slice_thickness
            * self.initialization_settings["slice_profile_scale"],
            fwhm_rect=0.0,
        )
        rotation = rotation.reshape(rotation.shape[:-4])
        # Fourier images have their origin at N/2. SliceProjectionOp centers an
        # even grid at (N-1)/2, so correct the output image's in-plane half voxel.
        # Retain the small measured in-plane slice-position offsets as well.
        # Rotate a tensor: SpatialDimension compresses constant components,
        # while Rotation's SpatialDimension input stacks without broadcasting.
        inplane_offset = torch.stack(
            (
                torch.zeros_like(slice_shift),
                position.y.expand(position.shape).squeeze() / resolution - 0.5,
                position.x.expand(position.shape).squeeze() / resolution - 0.5,
            ),
            dim=-1,
        )
        rotated_offset = rotation(inplane_offset)
        global_offset = mr2.data.SpatialDimension(
            *rotated_offset.unbind(-1)
        ).to(device="cuda")
        projection = mr2.operators.SliceProjectionOp(
            input_shape=mr2.data.SpatialDimension(
                volume_resolution, volume_resolution, volume_resolution
            ),
            output_shape=mr2.data.SpatialDimension(
                1,
                kdata.header.recon_matrix.y,
                kdata.header.recon_matrix.x,
            ),
            slice_rotation=rotation.cuda(),
            slice_shift=slice_shift.cuda(),
            global_offset=global_offset,
            slice_profile=slice_profile.cuda(),
            optimize_for="adjoint",
        )
        print("Initialization: estimating 3D CSM")
        csm, csm_target = self.estimate_initialization_csm(kdata, projection)
        print("Initialization: reconstructing 2D dynamic images")
        dynamic_data = kdata.rearrange(
            "... (time k1) k0 -> time ... k1 k0",
            time=self.initialization_settings["n_dynamics"],
        )
        dynamic_images = []
        for dynamic_frame in tqdm(
            dynamic_data, desc="Initialization dynamic reconstruction"
        ):
            reconstruction = (
                mr2.algorithms.reconstruction.RegularizedIterativeSENSEReconstruction(
                    dynamic_frame,
                    csm=csm,
                    n_iterations=self.initialization_settings[
                        "image_reconstruction_iterations"
                    ],
                    regularization_weight=self.initialization_settings[
                        "image_reconstruction_regularization_weight"
                    ],
                ).cuda()
            )
            dynamic_images.append(reconstruction(dynamic_frame.cuda()).cpu())
            del reconstruction
            torch.cuda.empty_cache()
        dynamic_images = dynamic_images[0].concatenate(*dynamic_images[1:], dim=0)
        print("Initialization: dictionary matching")
        cardiac_phase = (
            dynamic_data.header.acq_info.user.float0.mean(-2)
            .flatten(1)
            .median(1)
            .values.remainder(1)
        )
        diastole = cardiac_phase > self.initialization_settings["diastole_phase_min"]
        inversion_time = dynamic_data.header.acq_info.user.float1.flatten(1).mean(1)
        raw_parameter_slices = self.dictionary_match_initialization(
            inversion_time[diastole],
            dynamic_images.data[diastole] * self.sampler_settings["k_scale"],
        )
        m0_magnitude = (
            (
                raw_parameter_slices[..., 0].square()
                + (0.5 * raw_parameter_slices[..., 1]).square()
            )
            .sqrt()
            .squeeze(-4)
        )
        raw_parameter_slices = raw_parameter_slices.squeeze(-4).movedim(-1, -4).cuda()
        object_mask = (
            m0_magnitude
            > self.initialization_settings["parameter_object_threshold"]
            * m0_magnitude.amax(dim=(-2, -1), keepdim=True)
        ).unsqueeze(-4)
        object_weight = object_mask.float()
        print("Initialization: backprojecting fitted parameters")
        (norm,) = projection.H(object_weight)
        object_mask = (norm > 0.5).squeeze(0).squeeze(0).squeeze(0)
        (parameter_target,) = projection.H(raw_parameter_slices * object_weight)
        norm = torch.where(norm > 0.3, 1 / norm, 0)
        parameter_target = (
            (parameter_target * norm).squeeze(0).movedim(-4, -1).contiguous()
        )
        csm_target = csm_target.squeeze(0).movedim(-4, -1).contiguous()
        valid_mask = (
            object_mask
            & torch.isfinite(parameter_target).all(-1)
            & torch.isfinite(csm_target).all(-1)
        )
        valid_indices = valid_mask.flatten().nonzero().squeeze(-1)
        z_index = torch.div(
            valid_indices, volume_resolution * volume_resolution, rounding_mode="floor"
        )
        y_index = (
            torch.div(valid_indices, volume_resolution, rounding_mode="floor")
            % volume_resolution
        )
        x_index = valid_indices % volume_resolution
        volume_coordinates = (
            torch.stack((z_index, y_index, x_index), dim=-1).to(torch.float32) + 0.5
        ) / volume_resolution
        coordinates = (
            reference_orientation.cuda()(volume_coordinates - 0.5) / 2**0.5 + 0.5
        )
        return (
            coordinates,
            parameter_target.flatten(0, -2)[valid_indices],
            csm_target.flatten(0, -2)[valid_indices],
            parameter_target.cpu(),
        )

    def make_plane_coordinates(self, local_axes, size=200, low=0.25, high=0.75):
        """Create normalized coordinates in a reference-oriented plane."""
        orientation = self.reference_orientation
        return make_oriented_plane_coordinates(
            orientation, local_axes=local_axes, size=size, low=low, high=high
        )

    def scanner_to_reference_coordinates(self, coordinates):
        """Transform normalized INR scanner coordinates to target-volume coordinates."""
        reference_orientation = self.reference_orientation
        return reference_orientation((coordinates - 0.5) * 2**0.5, inverse=True) + 0.5

    def create_initialization_target_figure(self, parameter_target):
        """Plot nominal and reference-oriented cuts through the classical T1 target."""
        resolution = self.initialization_settings["volume_resolution"]
        _, _, t1_volume, _ = self.signal_model.split_values(
            parameter_target.reshape(resolution, resolution, resolution, -1)
        )
        center = resolution // 2
        nominal_cuts = (
            t1_volume[center],
            t1_volume[:, center],
            t1_volume[:, :, center],
        )
        plane_specs = [
            ("reference plane", (1, 2)),
            ("slice/phase", (0, 1)),
            ("slice/read", (0, 2)),
        ]
        columns = max(3, self.mr2_kdata.data.shape[0])
        figure, axes_grid = plt.subplots(3, columns, figsize=(3.25 * columns, 10))
        for column, (title, nominal_cut) in enumerate(
            zip(("array z", "array y", "array x"), nominal_cuts, strict=True)
        ):
            image_artist = axes_grid[0, column].matshow(
                nominal_cut.detach().cpu(), vmin=0.2, vmax=1.5, cmap="magma"
            )
            axes_grid[0, column].set_title(f"T1 {title} center")
            plt.colorbar(image_artist, ax=axes_grid[0, column])
        for column, (title, local_axes) in enumerate(plane_specs):
            coordinates = self.scanner_to_reference_coordinates(
                self.make_plane_coordinates(local_axes)
            ).to(t1_volume.device)
            oriented_cut = sample_volume_at_coordinates(t1_volume, coordinates)
            image_artist = axes_grid[1, column].matshow(
                oriented_cut.detach().cpu(), vmin=0.2, vmax=1.5, cmap="magma"
            )
            axes_grid[1, column].set_title(f"T1 {title}")
            plt.colorbar(image_artist, ax=axes_grid[1, column])
        for rotation_index in range(self.mr2_kdata.data.shape[0]):
            orientation = self.mr2_kdata[
                rotation_index, 0, 0, 0, 0
            ].header.acq_info.orientation.reshape(-1)[0]
            coordinates = self.scanner_to_reference_coordinates(
                make_oriented_plane_coordinates(orientation)
            ).to(t1_volume.device)
            rotation_cut = sample_volume_at_coordinates(t1_volume, coordinates)
            image_artist = axes_grid[2, rotation_index].matshow(
                rotation_cut.detach().cpu(), vmin=0.2, vmax=1.5, cmap="magma"
            )
            axes_grid[2, rotation_index].set_title(
                f"T1 acquisition rotation {rotation_index}"
            )
            plt.colorbar(image_artist, ax=axes_grid[2, rotation_index])
        for axis in axes_grid.ravel():
            axis.set_axis_off()
        figure.tight_layout()
        return figure

    def create_initialization_alignment_figure(self, parameter_target, parameter_model):
        """Compare classical T1 targets and current INR predictions in matched planes."""
        resolution = self.initialization_settings["volume_resolution"]
        _, _, t1_volume, _ = self.signal_model.split_values(
            parameter_target.reshape(resolution, resolution, resolution, -1)
        )
        plane_specs = [
            ("reference plane", (1, 2)),
            ("slice/phase", (0, 1)),
            ("slice/read", (0, 2)),
        ]
        figure, axes_grid = plt.subplots(3, 3, figsize=(10, 10))
        with torch.no_grad():
            for column, (title, local_axes) in enumerate(plane_specs):
                scanner_coordinates = self.make_plane_coordinates(local_axes)
                reference_coordinates = self.scanner_to_reference_coordinates(
                    scanner_coordinates
                ).to(t1_volume.device)
                target = sample_volume_at_coordinates(t1_volume, reference_coordinates)
                prediction = parameter_model(scanner_coordinates.cuda())
                _, _, prediction, _ = self.signal_model.split_values(prediction)
                prediction = prediction.reshape(target.shape).cpu()
                for row, (label, image, vmax) in enumerate(
                    (
                        ("target", target, 1.5),
                        ("INR", prediction, 1.5),
                        ("error", (prediction - target).abs(), 0.5),
                    )
                ):
                    image_artist = axes_grid[row, column].matshow(
                        image.detach().cpu(), vmin=0, vmax=vmax, cmap="magma"
                    )
                    axes_grid[row, column].set_title(f"T1 {label}: {title}")
                    plt.colorbar(image_artist, ax=axes_grid[row, column])
        for axis in axes_grid.ravel():
            axis.set_axis_off()
        figure.tight_layout()
        return figure

    def create_reconstruction_figure(self, csm_model, parameter_model):
        """Create orthogonal parameter maps and reference-plane CSM plots."""
        figure, axes_grid = plt.subplots(4, 3, figsize=(8, 10))
        diagnostics = {}
        for ax in axes_grid.ravel():
            ax.set_axis_off()
        plane_specs = [
            ("reference plane", (1, 2)),
            ("slice/phase", (0, 1)),
            ("slice/read", (0, 2)),
        ]
        with torch.no_grad():
            for column, (title, axes) in enumerate(plane_specs):
                plot_coordinates = self.make_plane_coordinates(axes).cuda()
                real_m0, imag_m0, t1, _ = self.signal_model.split_values(
                    parameter_model(plot_coordinates).reshape(200, 200, -1).cpu()
                )
                m0 = real_m0 + 1j * imag_m0
                t1_plot = t1
                if title == "slice/phase":
                    object_mask = m0.abs() > 0.05 * m0.abs().max()
                    slice_mask = object_mask[1:, :] & object_mask[:-1, :]
                    phase_mask = object_mask[:, 1:] & object_mask[:, :-1]
                    slice_difference = (t1_plot[1:, :] - t1_plot[:-1, :]).abs()
                    phase_difference = (t1_plot[:, 1:] - t1_plot[:, :-1]).abs()
                    slice_mean = slice_difference[slice_mask].mean()
                    phase_mean = phase_difference[phase_mask].mean()
                    diagnostics.update(
                        {
                            "quality/t1_slice_difference_mean": scalar(slice_mean),
                            "quality/t1_phase_difference_mean": scalar(phase_mean),
                            "quality/t1_slice_to_phase_difference_ratio": scalar(
                                slice_mean / phase_mean.clamp_min(1e-12)
                            ),
                        }
                    )
                axes_grid[0, column].set_title(f"T1 {title}")
                plt.colorbar(
                    axes_grid[0, column].matshow(
                        t1_plot, vmin=0.2, vmax=1.5, cmap="magma"
                    ),
                    ax=axes_grid[0, column],
                )
                axes_grid[1, column].set_title(f"|M0| {title}")
                plt.colorbar(
                    axes_grid[1, column].matshow(m0.abs()), ax=axes_grid[1, column]
                )
            csm_maps = torch.view_as_complex(
                csm_model(self.make_plane_coordinates((1, 2)).cuda()).reshape(
                    200, 200, -1, 2
                )
            ).cpu()
        for coil in range(6):
            ax = axes_grid[2 + coil // 3, coil % 3]
            ax.set_title(f"|CSM {coil}| reference")
            plt.colorbar(
                ax.matshow(csm_maps[:, :, coil].abs(), cmap="gray", vmin=0, vmax=1),
                ax=ax,
            )
        figure.tight_layout()
        return (figure, diagnostics)

    def create_motion_t1_video(self, parameter_model, motion_model):
        size = 100
        coordinates = self.make_plane_coordinates(
            (0, 2), size=size, low=0.375, high=0.625
        ).cuda()
        frames = []
        wire_frames = []
        motions = []
        motion_norms = []
        motion_maxima = []
        orientation = self.reference_orientation.cuda()
        colormap = matplotlib.colormaps["magma"]
        with torch.no_grad():
            for phase in torch.linspace(0, 1, 50, device=coordinates.device):
                cardiac_phase = (phase - 0.5).expand(coordinates.shape[:-1] + (1,))
                wall_time = (3.5 + phase).expand(coordinates.shape[:-1] + (1,))
                motion = motion_model(coordinates, cardiac_phase, wall_time)
                motions.append(motion.detach().cpu().reshape(size, size, 3))
                motion_norm = motion.norm(dim=-1)
                motion_norms.append(motion_norm.mean().detach().cpu())
                motion_maxima.append(motion_norm.max().detach().cpu())
                coord = coordinates + motion
                _, _, t1, _ = self.signal_model.split_values(
                    parameter_model(coord).reshape(size, size, -1)
                )
                t1 = t1.detach().cpu()
                frame = (
                    colormap(((t1 - 0.2) / 1.3).clamp(0, 1).numpy())[..., :3] * 255
                ).astype(np.uint8)
                frames.append(frame)
                local_coordinates = orientation(coord - 0.5, inverse=True) + 0.5
                corrected_plane = (
                    local_coordinates.reshape(size, size, 3)[..., (0, 2)].detach().cpu()
                )
                grid_coordinate = (corrected_plane - 0.375) / 0.025
                distance_to_grid = (
                    torch.remainder(grid_coordinate + 0.5, 1.0) - 0.5
                ).abs()
                grid_mask = (distance_to_grid < 0.035).any(dim=-1).numpy()
                wire_frame = (0.35 * frame).astype(np.uint8)
                wire_frame[grid_mask] = np.array([0, 220, 255], dtype=np.uint8)
                wire_frames.append(wire_frame)
        motion_stack = torch.stack(motions)
        phase_mean_motion = motion_stack.mean(dim=0)
        dynamic_motion = motion_stack - phase_mean_motion
        stats = {
            "motion/video_grid_mean_norm": torch.stack(motion_norms).mean().item(),
            "motion/video_grid_max_norm": torch.stack(motion_maxima).max().item(),
            "motion/video_static_component_norm": phase_mean_motion.norm(dim=-1)
            .mean()
            .item(),
            "motion/video_dynamic_component_norm": dynamic_motion.norm(dim=-1)
            .mean()
            .item(),
            "motion/video_temporal_std": motion_stack.std(dim=0, unbiased=False)
            .norm(dim=-1)
            .mean()
            .item(),
            "motion/video_cycle_mismatch": (motion_stack[0] - motion_stack[-1])
            .norm(dim=-1)
            .mean()
            .item(),
        }
        return (
            np.stack(frames).transpose(0, 3, 1, 2),
            np.stack(wire_frames).transpose(0, 3, 1, 2),
            stats,
        )

    def initialize(self):
        """Fit parameter/coil networks to classical reconstructions before motion."""
        started = time.monotonic()
        # The sampler converts its own acquisition to scaled image-space readouts.
        # Classical reconstruction needs a fresh copy of the original k-space.
        kdata = KData.from_mr2(self.data_path)
        orientation = kdata[0, 0, 0, 0, 0].header.acq_info.orientation.reshape(-1)[0]
        coordinates, parameters, coils, plot_volume = (
            self.reconstruct_initialization_targets(kdata, orientation)
        )
        del kdata
        if not coordinates.numel():
            raise RuntimeError(
                "Classical reconstruction produced no valid initialization targets"
            )
        with self.plotting():
            self.logger.figure(
                "classical_initialization_target",
                self.create_initialization_target_figure(plot_volume),
                0,
            )
        optimizer = torch.optim.AdamW(
            [*self.parameter_model.parameters(), *self.csm_model.parameters()],
            lr=self.initialization_settings["max_lr"],
            weight_decay=0.01,
        )
        target_seconds = time.monotonic() - started
        for iteration in tqdm(
            range(self.training_settings["initialization_steps"]),
            desc="Classical initialization",
        ):
            self.iteration = iteration
            indices = torch.randint(
                coordinates.shape[0],
                (self.initialization_settings["samples_per_step"],),
                device=coordinates.device,
            )
            parameter_loss = torch.nn.functional.mse_loss(
                self.parameter_model(coordinates[indices]), parameters[indices]
            )
            coil_loss = torch.nn.functional.mse_loss(
                self.csm_model(coordinates[indices]), torch.view_as_real(coils[indices])
            )
            loss = (
                self.initialization_settings["parameter_loss_scale"] * parameter_loss
                + self.initialization_settings["csm_loss_scale"] * coil_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            values = {
                "iteration": iteration,
                "phase": "classical_initialization",
                "losses/total": scalar(loss),
                "losses/initialization_parameter": scalar(parameter_loss),
                "losses/initialization_csm": scalar(coil_loss),
            }
            if iteration % self.training_settings["plot_every"] == 0:
                with self.plotting():
                    figure, diagnostics = self.create_reconstruction_figure(
                        self.csm_model, self.parameter_model
                    )
                    self.logger.figure("reconstruction", figure, iteration)
                    self.logger.figure(
                        "initialization_alignment",
                        self.create_initialization_alignment_figure(
                            plot_volume, self.parameter_model
                        ),
                        iteration,
                    )
                values.update(diagnostics)
            self.logger.log(values)
        optimizer.zero_grad(set_to_none=True)
        del optimizer, coordinates, parameters, coils, plot_volume
        gc.collect()
        torch.cuda.empty_cache()
        self.timings = {
            "classical_targets_seconds": target_seconds,
            "initialization_total_seconds": time.monotonic() - started,
        }
        self.save_checkpoint("initialized.pt", phase="initialized")

    def t1_smoothness(self, coordinates, step):
        """M0-weighted finite-difference penalty on nearby reference coordinates."""
        settings = self.loss_settings
        ramp = min(
            (step - settings["t1_smooth_start_step"] + 1)
            / max(settings["t1_smooth_ramp_steps"], 1),
            1.0,
        )
        weight = settings["t1_smooth_fine_scale"] * ramp
        indices = torch.randint(
            coordinates.shape[0],
            (settings["t1_smooth_samples"],),
            device=coordinates.device,
        )
        center = coordinates.detach()[indices]
        eps = settings["t1_smooth_fine_eps"]
        neighbor = (center + torch.randn_like(center) * eps).clamp(0, 1)
        real_m0, imag_m0, t1_center, _ = self.signal_model.split_values(
            self.parameter_model(center)
        )
        _, _, t1_neighbor, _ = self.signal_model.split_values(
            self.parameter_model(neighbor)
        )
        gradient = (t1_center - t1_neighbor) / eps
        charbonnier = settings["t1_smooth_charbonnier_eps"]
        penalty = (gradient.square() + charbonnier**2).sqrt() - charbonnier
        magnitude = (real_m0.square() + imag_m0.square()).sqrt().detach()
        object_weight = (magnitude / (0.05 * magnitude.amax()).clamp_min(1e-6)).clamp(
            max=1
        )
        smoothness = (penalty * object_weight).sum() / object_weight.sum().clamp_min(1)
        contribution = weight * smoothness
        return contribution, {
            "losses/t1_smooth_fine": scalar(smoothness),
            "losses/t1_smooth_fine_weighted": scalar(contribution),
            "weights/t1_smooth_fine": weight,
            "weights/t1_smooth_ramp": ramp,
        }

    def training_loss(self, step, diagnostics=False):
        """Sample readouts and evaluate data, coil-phase, T1, and motion losses."""
        frozen = step < self.training_settings["motion_only_steps"]
        affine = step >= self.training_settings["geometry_start_step"]
        measured, coordinates, shape, ti, wall_time, cardiac_phase = (
            self.measurement_sampler(enable_geometry=affine)
        )
        motion = self.motion_model(coordinates, cardiac_phase, wall_time)
        corrected = coordinates + motion
        raw_parameters = self.parameter_model(corrected).reshape(*shape)
        # Coils use the refined acquisition geometry; only tissue is motion-warped.
        csm_components = self.csm_model(coordinates).reshape(*shape, 2)
        csm = torch.view_as_complex(csm_components)
        signal = torch.view_as_complex(self.signal_model(raw_parameters, ti))
        predicted = (signal[..., None] * csm).mean(-2)
        data_loss = torch.nn.functional.mse_loss(
            torch.view_as_real(measured), torch.view_as_real(predicted)
        )
        loss = data_loss
        values = {
            "iteration": self.iteration,
            "phase": "motion_only"
            if frozen
            else ("joint_static_motion_affine" if affine else "joint_static_motion"),
            "losses/data_consistency": scalar(data_loss),
            "motion_norm": scalar(motion.norm(dim=-1).mean()),
        }
        prior_end = self.loss_settings["csm_prior_end_step"]
        if step < prior_end and not frozen:
            weight = self.loss_settings["csm_phase_prior_start"] + (
                self.loss_settings["csm_phase_prior_end"]
                - self.loss_settings["csm_phase_prior_start"]
            ) * step / max(prior_end - 1, 1)
            prior = (
                csm_components[..., 1].square().mean()
                + self.loss_settings["csm_negative_real_scale"]
                * torch.nn.functional.relu(-csm_components[..., 0]).square().mean()
            )
            loss = loss + weight * prior
            values.update(
                {"losses/csm_phase_prior": scalar(prior), "weights/csm_prior": weight}
            )
        if (
            not frozen
            and self.loss_settings["t1_smooth_fine_scale"] > 0
            and step >= self.loss_settings["t1_smooth_start_step"]
        ):
            contribution, smooth_values = self.t1_smoothness(corrected, step)
            loss = loss + contribution
            values.update(smooth_values)
            values["losses/t1_smooth_fraction_of_data"] = scalar(
                contribution / data_loss.clamp_min(1e-12)
            )
        indices = torch.randint(
            coordinates.shape[0], (2048,), device=coordinates.device
        )
        jacobian_loss = motion_jacobian_det_loss(
            lambda x, *t: x + self.motion_model(x, *t),
            coordinates[indices],
            cardiac_phase[indices],
            wall_time[indices],
        )
        motion_penalty = self.motion_settings["motion_jac_scale"] * jacobian_loss
        loss = loss + motion_penalty
        values.update(
            {
                "losses/motion_jacobian": scalar(jacobian_loss),
                "losses/motion_regularization": scalar(motion_penalty),
                "losses/total": scalar(loss),
            }
        )
        if diagnostics:
            with torch.no_grad():
                zero_signal = torch.view_as_complex(
                    self.signal_model(
                        self.parameter_model(coordinates).reshape(*shape), ti
                    )
                )
                zero_prediction = (zero_signal[..., None] * csm).mean(-2)
                zero_loss = torch.nn.functional.mse_loss(
                    torch.view_as_real(measured), torch.view_as_real(zero_prediction)
                )
                residual = (
                    torch.view_as_real(measured - predicted).square().flatten(1).mean(1)
                )
                power = torch.view_as_real(measured).square().flatten(1).mean(1)
                magnitude_loss = torch.nn.functional.mse_loss(
                    measured.abs().square().sum(-1).sqrt(), signal.abs().mean(-1)
                )
                values.update(
                    {
                        "losses/magnitude": scalar(magnitude_loss),
                        "losses/zero_motion_data_consistency": scalar(zero_loss),
                        "motion/data_consistency_gain_vs_zero": scalar(
                            zero_loss - data_loss
                        ),
                        "motion/data_consistency_ratio_vs_zero": scalar(
                            data_loss / zero_loss.clamp_min(1e-12)
                        ),
                        "diagnostics/relative_residual_mean": scalar(
                            (residual / power.clamp_min(1e-12)).mean()
                        ),
                        "coordinates/parameter_oob_fraction": scalar(
                            ((corrected < 0) | (corrected > 1)).any(-1).float().mean()
                        ),
                        "coordinates/csm_oob_fraction": scalar(
                            ((coordinates < 0) | (coordinates > 1))
                            .any(-1)
                            .float()
                            .mean()
                        ),
                        "geometry/active": float(affine),
                        "geometry/affine_norm": scalar(
                            self.measurement_sampler.affine_adj.norm()
                        ),
                        "geometry/position_norm": scalar(
                            self.measurement_sampler.pos_adj.norm()
                        ),
                    }
                )
        return loss, values

    def train(self):
        """Run the fixed initialized schedule; save inference checkpoints."""
        settings = self.training_settings
        steps = settings["steps"]
        static_steps = steps - settings["motion_only_steps"]
        groups = {
            "parameter": OptimizerGroup(
                self.parameter_settings["optimizer"],
                self.parameter_model.parameters(),
                static_steps,
            ),
            "csm": OptimizerGroup(
                self.csm_settings["optimizer"],
                self.csm_model.parameters(),
                static_steps,
            ),
            "motion": OptimizerGroup(
                self.motion_settings["optimizer"], self.motion_model.parameters(), steps
            ),
            "geometry": OptimizerGroup(
                self.geometry_opt_settings,
                (self.measurement_sampler.pos_adj, self.measurement_sampler.affine_adj),
                steps - settings["geometry_start_step"],
            ),
        }
        started = time.monotonic()
        for step in tqdm(range(steps), desc="End-to-end training"):
            self.iteration = settings["initialization_steps"] + step
            diagnostics = step % self.logging_settings["scalar_every"] == 0
            loss, values = self.training_loss(step, diagnostics)
            loss.backward()
            if step < settings["motion_only_steps"]:
                groups["parameter"].reset()
                groups["csm"].reset()
            else:
                groups["parameter"].step()
                groups["csm"].step()
            groups["motion"].step()
            if step >= settings["geometry_start_step"]:
                groups["geometry"].step()
            if diagnostics:
                values.update(
                    {
                        f"lr/{name}": group.optimizer.param_groups[0]["lr"]
                        for name, group in groups.items()
                    }
                )
            if step % settings["plot_every"] == 0 or step == steps - 1:
                with self.plotting():
                    figure, plot_values = self.create_reconstruction_figure(
                        self.csm_model, self.parameter_model
                    )
                    self.logger.figure("reconstruction", figure, self.iteration)
                    video, grid, motion_values = self.create_motion_t1_video(
                        self.parameter_model, self.motion_model
                    )
                    self.logger.video(
                        "motion_t1_slice_read_center", video, self.iteration
                    )
                    self.logger.video("motion_wire_grid_center", grid, self.iteration)
                values.update(plot_values)
                values.update(motion_values)
                gc.collect()
                torch.cuda.empty_cache()
            self.logger.log(values)
            if (step + 1) % 1000 == 0 and step != steps - 1:
                self.save_checkpoint("latest.pt", phase=values["phase"])
        self.timings["end_to_end_seconds"] = time.monotonic() - started
        self.save_checkpoint("checkpoint.pt", phase="complete")
        (self.output / "timings.json").write_text(
            json.dumps(self.timings, indent=2) + "\n"
        )
        if self.logger.run is not None:
            self.logger.run.summary.update(
                {"checkpoint_path": str(self.output / "checkpoint.pt"), **self.timings}
            )

    def save_checkpoint(self, filename, phase):
        """Atomic inference export, including the acquisition coordinate frame.

        This does not contain optimizer/RNG state and cannot resume training.
        """
        orientation = self.reference_orientation
        payload = {
            "schema": "niqi-inference-v1",
            "experiment_name": self.settings["recipe"],
            "settings": self.settings,
            "iteration": self.iteration,
            "phase": phase,
            "parameter_model": self.parameter_model.state_dict(),
            "csm_model": self.csm_model.state_dict(),
            "motion_model": self.unwrapped_motion_model.state_dict(),
            "position_adjustment": self.measurement_sampler.pos_adj.detach().cpu(),
            "affine_adjustment": self.measurement_sampler.affine_adj.detach().cpu(),
            "coordinate_frame": {
                "reference_basis_zyx": orientation(torch.eye(3)).cpu(),
                "position_mean_zyx_m": self.measurement_sampler.position_mean.detach().cpu(),
                "fov_m": self.sampler_settings["fov"],
                "normalization": "(position_zyx_m - position_mean_zyx_m) / (fov_m * sqrt(2)) + 0.5",
                "basis_convention": "Rows are R(e_i); scanner_offset = local_offset @ reference_basis_zyx",
                "plot_plane_coordinates": "R_inverse(normalized_scanner_coordinates - 0.5) + 0.5",
                "classical_volume_coordinates": "R_inverse((normalized_scanner_coordinates - 0.5) * sqrt(2)) + 0.5",
                "geometry_adjustments": "Per acquisition; affine and position corrections are separate from this nominal frame",
                "classical_grid_convention": "t=(voxel_index+0.5)/N; grid_sample align_corners=False; voxel size fov/N",
                "classical_projection_image_origin": "Output pixel N/2; local phase/read offset -0.5 voxel relative to SliceProjectionOp default",
            },
            "data_path": str(self.data_path),
            "timings": self.timings,
            "source_sha256": self.source_sha256,
        }
        fd, temporary = tempfile.mkstemp(dir=self.output, suffix=".pt.tmp")
        os.close(fd)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, self.output / filename)
        finally:
            Path(temporary).unlink(missing_ok=True)
