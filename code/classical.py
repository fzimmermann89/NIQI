#!/usr/bin/env python3
"""Reconstruct motion-corrected 3D images and fit MOLLI parameter maps.

Use --input for prepared k-space or --resume for a saved stage checkpoint.
Write results to a new --output directory. Checkpoints reference the prepared
input and earlier frame/alignment files, which must remain in place.

The image objective is ||W^.5(Ax-500y)||^2 + lambda ||Dxyz x||^2
+ mu ||x-S||^2, with A = F C M_f2m P. Initially lambda=0.1 and mu=0.
The five alternating steps use lambda=0.03 and mu=0.2*k, followed by
MOLLI dictionary fitting and map TV with weights a=0.01, c=0.1, T1=0.04.
Motion and coil sensitivities stay fixed during these steps. See CONFIG."""

import argparse
import gc
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

# Keep MR2 class names importable whether this file is run or imported.
sys.modules.setdefault("classical", sys.modules[__name__])
# Older MR2 checkpoints store the original module name.
sys.modules.setdefault("debug_proj_clean", sys.modules[__name__])

import h5py
import lightning
import mr2
import torch
import tqdm
from einops import rearrange


@dataclass(frozen=True)
class Config:
    n_frames: int = 24
    volume_size: int = 480
    csm_volume_size: int = 240
    alignment_crop_size: int = 140
    alignment_mask_size: int = 100
    data_scale: float = 500.0
    cg_iterations: int = 20
    initial_image_weight: float = 0.1
    loop_image_weight: float = 0.03
    outer_iterations: int = 5
    model_weight_step: float = 0.2
    tv_a: float = 0.01
    tv_c: float = 0.1
    tv_t1: float = 0.04
    coverage_cutoff: float = 0.05
    fit_slab_depth: int = 60
    dictionary_batch_size: int = 4096
    c_range: tuple[float, float, int] = (0.2, 3.0, 100)
    t1_range: tuple[float, float, int] = (0.1, 3.5, 150)
    diastole_low: float = 0.1
    diastole_high: float = 0.4
    slice_profile_factor: float = 1.3
    initial_slice_time_weight: float = 0.1
    initial_slice_space_weight: float = 0.05
    initial_slice_cg_iterations: int = 40
    registration_rounds: int = 2
    registration_epochs: int = 20
    registration_batch_size: int = 2
    alignment_rounds: int = 5
    seed: int = 0


CONFIG = Config()


class DeviceWrapper(mr2.operators.LinearOperator):
    def __init__(self, op: mr2.operators.LinearOperator):
        super().__init__()
        self.op = op

    @property
    def device(self) -> torch.device | None:
        for tensor in self.op.parameters():
            if tensor.numel() > 1:
                return tensor.device
        for tensor in self.op.buffers():
            if tensor.numel() > 1:
                return tensor.device
        return None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        xd = x.to(self.device) if self.device is not None else x
        return (self.op(xd)[0].to(x.device),)

    def adjoint(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        xd = x.to(self.device) if self.device is not None else x
        return (self.op.adjoint(xd)[0].to(x.device),)

    def _apply(self, fn, recurse=True):
        return self


def get_proj_op(header, global_offset=None, *, device="cuda"):
    if isinstance(device, int):
        device = torch.device(f"cuda:{device}")
    elif device is not None:
        device = torch.device(device)

    def move(x):
        if x is None:
            return None
        return x if device is None else x.to(device)

    resolution = (header.recon_fov / header.recon_matrix).x
    shift = header.acq_info.position.z.squeeze() / resolution
    profile = mr2.utils.slice_profiles.SliceSmoothedRectangular(
        fwhm_gauss=CONFIG.slice_profile_factor * header.recon_fov.z / resolution,
        fwhm_rect=0.0,
    )
    rotation = header.acq_info.orientation.reshape(
        header.acq_info.orientation.shape[:-4]
    )
    proj_op = mr2.operators.SliceProjectionOp(
        input_shape=move(mr2.data.SpatialDimension(*([CONFIG.volume_size] * 3))),
        output_shape=move(
            mr2.data.SpatialDimension(1, CONFIG.volume_size, CONFIG.volume_size)
        ),
        slice_rotation=move(rotation),
        slice_shift=move(shift),
        slice_profile=move(profile),
        optimize_for="adjoint",
        global_offset=move(global_offset),
    )
    return DeviceWrapper(proj_op)


def get_csm(kdata):
    reco = mr2.algorithms.reconstruction.DirectReconstruction(
        kdata[..., -200:, :], csm=None
    )
    img = reco(kdata[..., -200:, :])
    proj_op = get_proj_op(kdata.header)
    csm_fun = mr2.utils.apply_lowres(
        lambda x: mr2.algorithms.csm.inati(
            x, smoothing_width=21, n_iterations=10, extrapolate=True
        ),
        size=(CONFIG.csm_volume_size,) * 3,
        dim=(-3, -2, -1),
    )
    (csm_tensor,) = proj_op.H(img.data.cuda())
    csm_tensor = csm_fun(csm_tensor[None])
    csm_tensor = torch.nn.functional.normalize(csm_tensor, p=2, dim=-4, eps=1e-9)

    csm_tensor = proj_op(csm_tensor)[0].squeeze(-5)
    return mr2.data.CsmData(csm_tensor, img.header).cpu()


def reconstruct_slices(
    kdata_frames: mr2.data.KData,
    csm: mr2.data.CsmData,
    *,
    lambda_t=0.1,
    lambda_yx=0.05,
    n_iterations=40,
    device: int | str | torch.device = "cuda",
) -> mr2.data.IData:
    """Reconstruct each slice time series with quadratic spatial and temporal penalties."""
    kdata_flat = kdata_frames.rearrange(
        "time ... coils k2 k1 k0 -> (...) time  coils k2 k1 k0"
    )
    csm = csm.rearrange("... coils z y x -> (...) coils z y x")
    images = []
    nabla = mr2.operators.FiniteDifferenceOp(dim=(1, -2, -1), mode="forward")
    weights = torch.tensor([lambda_t, lambda_yx, lambda_yx]).sqrt()
    zero = torch.zeros(3, device=device)
    zero, weights = mr2.utils.unsqueeze_tensors_right(
        zero, weights, ndim=kdata_flat.ndim + 1
    )
    regularization_op = (weights * nabla).to(device)
    dcf = None
    fourier = None
    for k, c in zip(tqdm.tqdm(kdata_flat, total=len(kdata_flat)), csm):
        k = k.to(device)
        recon = mr2.algorithms.reconstruction.RegularizedIterativeSENSEReconstruction(
            k,
            csm=c.to(device).as_operator(),
            regularization_op=regularization_op,
            regularization_data=zero,
            regularization_weight=1.0,
            n_iterations=n_iterations,
            dcf=dcf,
            fourier_op=fourier,
        )
        image = recon(k).data.cpu()
        images.append(image)
        dcf = recon.dcf_op
        fourier = recon.fourier_op

    data = torch.cat(images, dim=0).swapaxes(1, 0)
    data = data.unflatten(1, kdata_frames.shape[1:-4])
    return mr2.data.IData.from_tensor_and_kheader(data, kdata_frames.header)


def molli_matcher(ti, batch_size):
    model = mr2.operators.models.MOLLI(ti).cuda()
    matcher = mr2.operators.DictionaryMatchOp(model, 0, batch_size=batch_size)
    matcher.append(
        torch.tensor(1.0).cuda(),
        torch.linspace(*CONFIG.c_range)[:, None].cuda(),
        torch.logspace(
            *torch.log10(torch.tensor(CONFIG.t1_range[:2])), CONFIG.t1_range[2]
        )[None, :].cuda(),
    )
    return matcher


def initial_fit(data: torch.Tensor, acq_info: mr2.data.AcqInfo):
    phase = acq_info.user.float0.mean(-2).remainder(1).flatten(1)
    diastole = (phase > 0.5).float().mean(1) >= 0.9
    if int(diastole.sum()) < 3:
        raise ValueError("Too few diastolic frames for initial slice fit")
    ti = acq_info.user.float1.flatten(1).mean(1)
    dict_op = molli_matcher(ti[diastole], batch_size=1024)
    (a, c, t1) = dict_op(data[diastole].cuda())
    signal_model = mr2.operators.models.MOLLI(ti).cuda()
    (signal,) = signal_model(a, c, t1)
    return signal.cpu(), a.cpu(), c.cpu(), t1.cpu()


class PairwiseSVFRegistration(lightning.LightningModule):
    """Estimate slice-wise SVF motion with a U-Net and symmetric NCC."""

    def __init__(
        self,
        *,
        max_velocity_px: float = 8.0,
        ncc_window: int = 31,
        smooth_weight: float = 0.01,
        temporal_velocity_weight: float = 0.005,
        temporal_acceleration_weight: float = 0.01,
        magnitude_weight: float = 3e-4,
        background_weight: float = 0.1,
        phase_consistency_weight: float = 0.003,
        phase_consistency_sigma: float = 0.07,
        phase_consistency_radius: float = 0.10,
        squaring_steps: int = 8,
        n_frames: int = 24,
        lr: float = 1e-3,
        warmup_fraction: float = 0.1,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.net = mr2.nn.nets.UNet(
            n_dim=2,
            n_channels_in=2 * n_frames,
            n_channels_out=2 * n_frames,
            n_features=(48, 64, 96, 128),
            attention_depths=(-1,),
            encoder_blocks_per_scale=2,
        )
        self.finite_difference = mr2.operators.FiniteDifferenceOp(
            dim=(-2, -1), mode="forward"
        )

    def _normalize_pair(
        self, source: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        source = torch.nan_to_num(source)
        target = torch.nan_to_num(target)
        pair = torch.cat((source, target), dim=-1).flatten(-3)
        shape = (*source.shape[:-3], 1, 1, 1)
        hi = torch.quantile(pair.abs(), 0.99, dim=-1, keepdim=True).reshape(shape)
        source = source / hi.clamp_min(1e-8)
        source = source / source.abs().clamp(min=1.0)
        target = target / hi.clamp_min(1e-8)
        target = target / target.abs().clamp(min=1.0)
        return source, target

    def _anatomy_mask(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        *,
        threshold: float = 0.2,
        input_smoothing: int = 15,
        dilation: int = 19,
        edge_smoothing: int = 15,
    ) -> torch.Tensor:
        shape = source.shape
        mask = torch.maximum(source.abs(), target.abs()).flatten(0, -4)
        mask = torch.nn.functional.avg_pool2d(
            mask,
            kernel_size=input_smoothing,
            stride=1,
            padding=input_smoothing // 2,
        )
        mask = (mask > threshold).to(dtype=source.dtype.to_real())
        mask = torch.nn.functional.max_pool2d(
            mask,
            kernel_size=dilation,
            stride=1,
            padding=dilation // 2,
        )
        mask = torch.nn.functional.avg_pool2d(
            mask,
            kernel_size=edge_smoothing,
            stride=1,
            padding=edge_smoothing // 2,
        ).clamp(0.0, 1.0)
        return mask.reshape(shape)

    def _sampling_op(self, v: torch.Tensor) -> mr2.operators.GridSamplingOp:
        return mr2.operators.GridSamplingOp.from_stationary_velocity(
            None,
            v[:, 0],
            v[:, 1],
            squaring_steps=self.hparams.squaring_steps,
            interpolation_mode="bilinear",
            padding_mode="border",
        )

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        x = torch.cat((source, target), dim=2).flatten(1, 2).abs()
        v = self.hparams.max_velocity_px * torch.tanh(self.net(x))
        return v.unflatten(1, (self.hparams.n_frames, 2))

    def predict_velocity(
        self, source: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        source, target = self._normalize_pair(source[None], target[None])
        return self.forward(source, target)[0]

    def sampling_operators(
        self, source: torch.Tensor, target: torch.Tensor
    ) -> tuple[mr2.operators.GridSamplingOp, mr2.operators.GridSamplingOp]:
        source = source.to(self.device)
        target = target.to(self.device)
        v = self.predict_velocity(source, target)
        return self._sampling_op(v).to(source.device), self._sampling_op(-v).to(
            source.device
        )

    def on_after_batch_transfer(
        self,
        batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        dataloader_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        source, target, phase = batch
        source, target = self._normalize_pair(source, target)
        return source, target, phase

    def loss(
        self, source: torch.Tensor, target: torch.Tensor, phase: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mask = self._anatomy_mask(source, target)
        v = self.forward(source, target)
        source_flat = source.flatten(0, 1)
        target_flat = target.flatten(0, 1)
        v_flat = v.flatten(0, 1)

        forward_op = self._sampling_op(v_flat)
        backward_op = self._sampling_op(-v_flat)
        (source_to_target,) = forward_op(source_flat)
        (target_to_source,) = backward_op(target_flat)

        (ncc_forward,) = mr2.operators.functionals.NCC(
            target=target_flat.unsqueeze(-3),
            weight=mask.flatten(0, 1).unsqueeze(-3).float().clamp(min=0.1),
            window_size=self.hparams.ncc_window,
            reduction="full",
            eps=1e-6,
        )(source_to_target.unsqueeze(-3))
        (ncc_backward,) = mr2.operators.functionals.NCC(
            target=source_flat.unsqueeze(-3),
            weight=mask.flatten(0, 1).unsqueeze(-3).float().clamp(min=0.1),
            window_size=self.hparams.ncc_window,
            reduction="full",
            eps=1e-6,
        )(target_to_source.unsqueeze(-3))
        image_loss = 2.0 - ncc_forward - ncc_backward
        (velocity_grad,) = self.finite_difference(v_flat)
        smooth_loss = velocity_grad.square().mean()
        temporal_velocity_loss = v.new_zeros(())
        temporal_acceleration_loss = v.new_zeros(())
        if v.shape[1] > 1:
            temporal_velocity_loss = (v[:, 1:] - v[:, :-1]).square().mean()
        if v.shape[1] > 2:
            temporal_acceleration_loss = (
                (v[:, :-2] - 2 * v[:, 1:-1] + v[:, 2:]).square().mean()
            )
        phase = phase.remainder(1)
        phase_dist = (phase[:, :, None] - phase[:, None, :]).abs()
        phase_dist = torch.minimum(phase_dist, 1.0 - phase_dist)
        phase_weight = torch.exp(
            -((phase_dist / self.hparams.phase_consistency_sigma) ** 2)
        )
        frame_idx = torch.arange(v.shape[1], device=v.device)
        direct_neighbor = (frame_idx[:, None] - frame_idx[None, :]).abs() <= 1
        phase_weight = phase_weight * (
            (phase_dist <= self.hparams.phase_consistency_radius).to(v.dtype)
            * (~direct_neighbor).to(v.dtype)
        )
        phase_diff = (v[:, :, None] - v[:, None]).square().mean(dim=(-3, -2, -1))
        phase_consistency_loss = (
            phase_weight * phase_diff
        ).sum() / phase_weight.sum().clamp_min(1e-6)
        magnitude_loss = v.square().mean()
        background_loss = ((1.0 - mask) * v.square().sum(dim=2, keepdim=True)).mean()
        total_loss = (
            image_loss
            + self.hparams.smooth_weight * smooth_loss
            + self.hparams.temporal_velocity_weight * temporal_velocity_loss
            + self.hparams.temporal_acceleration_weight * temporal_acceleration_loss
            + self.hparams.phase_consistency_weight * phase_consistency_loss
            + self.hparams.magnitude_weight * magnitude_loss
            + self.hparams.background_weight * background_loss
        )

        velocity_px = v.detach().square().sum(2).sqrt()
        metrics = {
            "train/loss": total_loss.detach(),
            "train/image": image_loss.detach(),
            "train/ncc_forward": ncc_forward.detach(),
            "train/ncc_backward": ncc_backward.detach(),
            "train/smooth": smooth_loss.detach(),
            "train/temporal_velocity": temporal_velocity_loss.detach(),
            "train/temporal_acceleration": temporal_acceleration_loss.detach(),
            "train/phase_consistency": phase_consistency_loss.detach(),
            "train/magnitude": magnitude_loss.detach(),
            "train/background": background_loss.detach(),
            "train/velocity_px": velocity_px.mean(),
        }
        return total_loss, metrics

    def training_step(
        self, batch: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        source, target, phase = batch
        loss, metrics = self.loss(source, target, phase)
        self.log_dict(metrics, prog_bar=True, on_step=True, on_epoch=True)
        lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.log("lr", lr, on_step=True, on_epoch=False)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.hparams.lr, weight_decay=1e-3
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.hparams.lr,
            total_steps=max(1, self.trainer.estimated_stepping_batches),
            pct_start=self.hparams.warmup_fraction,
            anneal_strategy="cos",
            div_factor=10.0,
            final_div_factor=100.0,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def rotated_search_mask(
    shape: mr2.data.SpatialDimension[int],
    rotation: mr2.data.Rotation,
    *,
    max_perpendicular: float = 2.0,
    max_inplane: float = 20.0,
) -> torch.Tensor:
    """Limit registration shifts along the slice normal and in-plane axes."""

    zyx = [
        torch.arange(s, device=rotation.device, dtype=torch.float32) - s // 2
        for s in shape.zyx
    ]
    shift = torch.stack(torch.meshgrid(*zyx, indexing="ij"), dim=-1)
    shift = rotation(shift, inverse=True)
    mask = (
        (shift[..., 0].abs() <= max_perpendicular)
        & (shift[..., 1].abs() <= max_inplane)
        & (shift[..., 2].abs() <= max_inplane)
    )
    return mask[None, None]


class MotionGrid(mr2.data.Dataclass):
    x: torch.Tensor
    y: torch.Tensor

    def as_operator(self) -> mr2.operators.GridSamplingOp:
        return mr2.operators.GridSamplingOp(
            grid_z=None,
            grid_y=self.y.squeeze(-4, -3),
            grid_x=self.x.squeeze(-4, -3),
            interpolation_mode="bilinear",
            padding_mode="border",
        )


class EncodingState(mr2.data.Dataclass):
    csm: mr2.data.CsmData
    motion_m2f: MotionGrid
    motion_f2m: MotionGrid
    global_offset: mr2.data.SpatialDimension


def estimate_motion(img_frames, kdata_frames, output):
    n_outer_iterations = CONFIG.registration_rounds
    source_data = img_frames.data.detach().cpu()
    source_series = source_data.flatten(1, -3).movedim(0, 1)
    phase_data = kdata_frames.header.acq_info.user.float0.flatten(4).median(-1).values
    phase_series = phase_data.flatten(1).movedim(0, 1)
    fit_data = source_data

    model = PairwiseSVFRegistration(n_frames=source_series.shape[1])

    for outer in tqdm.trange(n_outer_iterations):
        signal, *_ = initial_fit(fit_data, kdata_frames.header.acq_info)
        target_series = signal.detach().cpu().flatten(1, -3).movedim(0, 1)
        dataset = torch.utils.data.TensorDataset(
            source_series.abs()[:, :, None],
            target_series.abs()[:, :, None],
            phase_series.float(),
        )
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=CONFIG.registration_batch_size, shuffle=True
        )
        trainer = lightning.Trainer(
            accelerator="gpu",
            devices=[torch.cuda.current_device()],
            max_epochs=CONFIG.registration_epochs,
            gradient_clip_val=1.0,
            logger=lightning.pytorch.loggers.CSVLogger(
                str(output), name="registration", version=f"round_{outer + 1:02d}"
            ),
            enable_checkpointing=False,
            enable_model_summary=False,
            log_every_n_steps=10,
        )
        model.train()
        trainer.fit(model, loader)

        registered_series = []
        grids_f2m = []
        grids_m2f = []
        torch.save(
            model.state_dict(), output / f"registration_round_{outer + 1:02d}.pt"
        )
        model.eval().cuda()
        with torch.no_grad():
            for source_item, target_item in zip(
                source_series, target_series, strict=True
            ):
                source = source_item.cuda()[:, None]
                target = target_item.cuda()[:, None]
                op_m2f, op_f2m = model.sampling_operators(source.abs(), target.abs())
                (registered,) = op_m2f(source)
                registered_series.append(registered[:, 0].detach().cpu())
                grids_f2m.append(op_f2m.grid.detach().cpu())
                grids_m2f.append(op_m2f.grid.detach().cpu())

        registered_data = (
            torch.stack(registered_series).movedim(0, 1).reshape_as(source_data)
        )
        fit_data = registered_data
    motion_grids_cpu_f2m = torch.stack(grids_f2m).unflatten(0, source_data.shape[1:-4])
    motion_grids_cpu_m2f = torch.stack(grids_m2f).unflatten(0, source_data.shape[1:-4])

    model.cpu()
    del model, trainer, op_m2f, op_f2m, source, target, registered
    cleanup_cuda()
    return fit_data, motion_grids_cpu_m2f, motion_grids_cpu_f2m


def align_stacks(fit_data, kdata, kdata_frames):
    _, a, _, t1 = initial_fit(fit_data, kdata_frames.header.acq_info)
    bh_data = t1.unsqueeze(-5).cuda()
    a = a.abs().unsqueeze(-5).cuda()
    global_offset = mr2.data.SpatialDimension.from_array_zyx(torch.zeros(1, 3))
    rotation = kdata.header.acq_info.orientation[..., 0, 0, 0, 0]
    orientations = [(i,) for i in range(bh_data.shape[0])]
    stacks = list(product(range(bh_data.shape[0]), range(bh_data.shape[1])))
    stages = [
        (orientations, 10.0, mr2.data.SpatialDimension(0.2, 0.5, 0.5)),
        (stacks, 2.0, mr2.data.SpatialDimension(0.1, 0.2, 0.2)),
    ]
    for groups, max_normal, stepsize in stages:
        # A single group leaves no other data to form the registration target.
        if len(groups) == 1:
            continue
        for _ in tqdm.trange(CONFIG.alignment_rounds, desc="Stack alignment"):
            proj_op = get_proj_op(kdata.header, global_offset)
            offsets = []
            for group in tqdm.tqdm(groups):
                m = torch.zeros(*bh_data.shape[:-4], 1)
                m[group] = 1
                m = mr2.utils.unsqueeze_right(m, bh_data.ndim - m.ndim).cuda()
                (moving,) = proj_op.H(bh_data * m)
                (norm,) = proj_op.H(m.expand(*m.shape[:-3], *bh_data.shape[-3:]))
                norm = torch.where(norm > 0.1, 1 / norm, 0)
                moving = moving.abs() * norm
                moving = mr2.utils.filters.gaussian_filter(moving, 1)
                m = 1 - m

                (norm,) = proj_op.H(m.expand(*m.shape[:-3], *bh_data.shape[-3:]))
                norm = torch.where(norm > 0.1, 1 / norm, 0)
                mask = (proj_op.H(a * m)[0] * norm) > 1e-5
                (reference,) = proj_op.H(bh_data * m)
                reference = reference.abs() * norm
                reference = mr2.utils.filters.gaussian_filter(reference, 1)
                del m, norm
                reference, moving, mask = map(
                    lambda x: mr2.utils.pad_or_crop(
                        x, (CONFIG.alignment_crop_size,) * 3
                    ),
                    (reference, moving, mask),
                )
                mask &= mr2.utils.pad_or_crop(
                    torch.ones((CONFIG.alignment_mask_size,) * 3), reference.shape[-3:]
                ).to(mask)

                gc.collect()
                search_mask = rotated_search_mask(
                    mr2.data.SpatialDimension(*([CONFIG.alignment_crop_size] * 3)),
                    rotation[group[0]],
                    max_perpendicular=max_normal,
                    max_inplane=10.0,
                ).cuda()
                gc.collect()
                offset = mr2.algorithms.image_registration.correlation_registration(
                    reference,
                    moving,
                    mask=mask,
                    search_mask=search_mask,
                )
                offsets.append(offset.cpu())
            offsets = offsets[0].concatenate(*offsets[1:], dim=0)
            offsets = offsets.rearrange(
                "(rot stack) -> rot stack 1", rot=bh_data.shape[0]
            )
            offsets_local = rotation(offsets, inverse=True)
            global_offset = global_offset + rotation(stepsize * offsets_local).cpu()
            global_offset = global_offset - global_offset.apply(torch.mean)
            del proj_op
            cleanup_cuda()
    return global_offset


class ParameterMaps(mr2.data.Dataclass, auto_reduce_repeats=False):
    a: torch.Tensor
    c: torch.Tensor
    t1: torch.Tensor


class VolumeFrame(mr2.data.Dataclass, auto_reduce_repeats=False):
    data: torch.Tensor
    index: int


class Checkpoint(mr2.data.Dataclass, auto_reduce_repeats=False):
    # UTF-8 JSON stored as bytes avoids depending on MR2's string decoder.
    metadata: torch.Tensor
    rng_cpu: torch.Tensor
    rng_cuda: torch.Tensor
    csm: mr2.data.CsmData | None = None
    images: torch.Tensor | None = None
    encoding: EncodingState | None = None
    raw: ParameterMaps | None = None
    denoised: ParameterMaps | None = None

    @property
    def info(self):
        return json.loads(bytes(self.metadata.tolist()).decode("utf-8"))


def cleanup_cuda():
    gc.collect()
    torch.cuda.empty_cache()


def save_mr2(data, path):
    """Export to a temporary MR2 file, then rename it after the write completes."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(".partial.mr2")
    data.save_as_mr2(temporary)
    temporary.rename(path)
    print(f"Saved {path}", flush=True)


def checkpoint(output, name, info, **fields):
    info = dict(info, schema_version=1, config=asdict(CONFIG))
    metadata = torch.tensor(list(json.dumps(info).encode("utf-8")), dtype=torch.uint8)
    state = Checkpoint(
        metadata=metadata,
        rng_cpu=torch.get_rng_state(),
        rng_cuda=torch.cuda.get_rng_state(),
        **fields,
    )
    path = output / name
    save_mr2(state, path)
    return state, path


def load_kspace(path):
    """Load prepared k-space and center its geometry in the first orientation."""
    kdata = mr2.data.KData.from_mr2(path)
    if kdata.data.shape[-1] != CONFIG.volume_size:
        raise ValueError(
            f"Expected readout size {CONFIG.volume_size}, got {kdata.data.shape[-1]}"
        )
    position = kdata.header.acq_info.position
    rotation = kdata.header.acq_info.orientation
    position = position - position.apply(torch.mean)
    kdata.header.acq_info.position = rotation(position, inverse=True)
    kdata.header.acq_info.orientation = rotation[:1].inv() @ rotation
    frames = kdata.rearrange("... (dyn k1) k0 -> dyn ... k1 k0", dyn=CONFIG.n_frames)
    return kdata, frames


def fit_timing(kdata_frames):
    ti = kdata_frames.header.acq_info.user.float1.flatten(1).mean(1)
    phase = (
        kdata_frames.header.acq_info.user.float0.mean(-2)
        .flatten(1)
        .median(1)
        .values.remainder(1)
    )
    diastole = (phase > CONFIG.diastole_high) | (phase < CONFIG.diastole_low)
    if int(diastole.sum()) < 3:
        raise ValueError("Too few diastolic frames for volumetric dictionary fit")
    return ti, phase, diastole


def estimate_encoding(kdata, kdata_frames, output, state, info):
    """Estimate motion and stack offsets, saving a checkpoint after each stage."""
    if state is None:
        csm = get_csm(kdata)
        images = reconstruct_slices(
            kdata_frames,
            csm,
            lambda_t=CONFIG.initial_slice_time_weight,
            lambda_yx=CONFIG.initial_slice_space_weight,
            n_iterations=CONFIG.initial_slice_cg_iterations,
        )
        state, _ = checkpoint(
            output,
            "01_slices.mr2",
            dict(info, stage="slices"),
            csm=csm,
            images=images.data,
        )
        del images
        cleanup_cuda()
    if state.info["stage"] == "slices":
        images = mr2.data.IData.from_tensor_and_kheader(
            state.images, kdata_frames.header
        )
        registered, m2f, f2m = estimate_motion(images, kdata_frames, output)
        encoding = EncodingState(
            csm=state.csm[None],
            motion_m2f=MotionGrid(
                *rearrange(
                    m2f,
                    "rot stack slice time y x dim -> dim time rot stack slice 1 1 y x",
                )
            ),
            motion_f2m=MotionGrid(
                *rearrange(
                    f2m,
                    "rot stack slice time y x dim -> dim time rot stack slice 1 1 y x",
                )
            ),
            global_offset=mr2.data.SpatialDimension.from_array_zyx(torch.zeros(1, 3)),
        )
        state, _ = checkpoint(
            output,
            "02_motion.mr2",
            dict(info, stage="motion"),
            encoding=encoding,
            images=registered,
        )
        del images, registered, m2f, f2m
        cleanup_cuda()
    if state.info["stage"] == "motion":
        offsets = align_stacks(state.images, kdata, kdata_frames)
        state.encoding.global_offset = offsets.rearrange(
            "rot stack 1 -> 1 rot stack 1 1 1 1 1"
        )
        state, path = checkpoint(
            output,
            "03_alignment.mr2",
            dict(info, stage="alignment"),
            encoding=state.encoding,
        )
        cleanup_cuda()
        return state.encoding, path
    raise ValueError(f"Unexpected encoding stage: {state.info['stage']}")


@torch.no_grad()
def reconstruct_frame(
    kdata, encoding, projection, spatial_weight, model_weight=0.0, prior=None, ti=None
):
    """Solve (A.H W A + lambda D.H D + mu I)x = A.H W (500y) + mu S.

    Freeze voxels with coverage <= CONFIG.coverage_cutoff at their initial values.
    """
    motion = encoding.motion_f2m.as_operator().cuda()
    coil = encoding.csm.as_operator().cuda()
    sampling = coil @ motion @ projection
    fourier = mr2.operators.FourierOp.from_kdata(kdata).cuda()
    dcf = mr2.data.DcfData.from_traj_voronoi(kdata.traj).cuda()
    (rhs,) = (fourier @ sampling).H(
        *dcf.as_operator()(kdata.data.cuda() * CONFIG.data_scale)
    )
    ones = torch.ones_like(
        encoding.csm.data.real.sum(dim=-4, keepdim=True), device="cuda"
    )
    (coverage,) = (motion @ projection).H(ones)
    inverse_coverage = torch.where(
        coverage > CONFIG.coverage_cutoff,
        coverage.clamp_min(CONFIG.coverage_cutoff).reciprocal(),
        0,
    )
    fourier_gram = fourier._non_uniform_fast_fourier_op.toeplitz(dcf).cuda()
    gram = sampling.H @ fourier_gram @ sampling
    difference = mr2.operators.FiniteDifferenceOp(
        dim=(-1, -2, -3), mode="forward"
    ).cuda()
    normal = gram + spatial_weight * difference.gram
    if prior is None:
        initial = rhs * inverse_coverage
    else:
        aa, cc, tt = (getattr(prior, key).cuda() for key in ("a", "c", "t1"))
        initial = aa * (1 - (1 + cc) * torch.exp(-ti.cuda() * cc / tt))
        del aa, cc, tt
        rhs = rhs + model_weight * initial
        normal = normal + model_weight
    residuals = []

    def callback(status):
        residuals.append(float(status["residual"][0].norm()))
        return True

    (volume,) = mr2.algorithms.optimizers.cg(
        normal,
        (rhs,),
        initial_value=(initial,),
        max_iterations=CONFIG.cg_iterations,
        tolerance=0,
        callback=callback,
        preconditioner_inverse=lambda x: (x * inverse_coverage,),
    )
    if not torch.isfinite(volume).all() or len(residuals) != CONFIG.cg_iterations:
        raise RuntimeError("Invalid volume or incomplete CG solve")
    return volume.cpu(), residuals


def reconstruct_series(kdata, kdata_frames, encoding, output, step, prior):
    folder = output / (
        "04_initial_frames" if step == 0 else f"06_loop_{step:02d}_frames"
    )
    folder.mkdir()
    projection = get_proj_op(
        kdata.header,
        encoding.global_offset.squeeze((0, -1, -2, -3, -4)),
        device="cuda",
    )
    ti, _, _ = fit_timing(kdata_frames)
    image_weight = (
        CONFIG.initial_image_weight if step == 0 else CONFIG.loop_image_weight
    )
    paths, traces = [], {}
    for i in tqdm.trange(CONFIG.n_frames, desc=f"3D reconstruction, loop {step}"):
        frame, traces[i] = reconstruct_frame(
            kdata_frames[i].squeeze(0),
            encoding[i].squeeze(0),
            projection,
            image_weight,
            CONFIG.model_weight_step * step,
            prior,
            ti[i],
        )
        path = folder / f"frame_{i:02d}.mr2"
        save_mr2(VolumeFrame(data=frame, index=i), path)
        paths.append(str(path.resolve()))
        del frame
        cleanup_cuda()
    (folder / "cg_residuals.json").write_text(json.dumps(traces, indent=2) + "\n")
    return paths


@torch.no_grad()
def fit_volume_maps(frame_paths, kdata_frames):
    """Fit the MOLLI dictionary in z slabs to limit GPU memory use."""
    ti, _, diastole = fit_timing(kdata_frames)
    matcher = molli_matcher(ti[diastole], batch_size=CONFIG.dictionary_batch_size)
    slabs = {key: [] for key in ("a", "c", "t1")}
    for z0 in tqdm.trange(
        0, CONFIG.volume_size, CONFIG.fit_slab_depth, desc="Dictionary fitting"
    ):
        z1 = min(z0 + CONFIG.fit_slab_depth, CONFIG.volume_size)
        frames = []
        for i in diastole.nonzero().flatten().tolist():
            # MR2 exports native HDF5 tensors; slice only the required slab on read.
            with h5py.File(frame_paths[i], "r") as f:
                frames.append(torch.from_numpy(f["data"][..., z0:z1, :, :]))
        data = torch.stack(frames).cuda()
        del frames
        fitted = matcher(data)
        for key, value in zip(slabs, fitted, strict=True):
            if not torch.isfinite(value).all():
                raise RuntimeError(f"Non-finite fitted {key}")
            slabs[key].append(value.cpu())
        del data, fitted
        cleanup_cuda()
    return ParameterMaps(
        **{key: torch.cat(value, dim=-3) for key, value in slabs.items()}
    )


@torch.no_grad()
def denoise_maps(maps):
    """Apply full-volume anisotropic TV to a, c and T1 using 100 PDHG iterations."""
    result = {}
    for key, weight in (("a", CONFIG.tv_a), ("c", CONFIG.tv_c), ("t1", CONFIG.tv_t1)):
        result[key] = mr2.algorithms.total_variation_denoising(
            getattr(maps, key).cuda(),
            (-1, -2, -3),
            torch.tensor(weight, device="cuda"),
        ).cpu()
        if not torch.isfinite(result[key]).all():
            raise RuntimeError(f"Non-finite denoised {key}")
        cleanup_cuda()
    return ParameterMaps(**result)


def validate_checkpoint(state):
    info = state.info
    if info.get("schema_version") != 1:
        raise ValueError("Unsupported checkpoint version")
    if info["stage"] not in ("slices", "motion", "alignment", "images", "maps"):
        raise ValueError(f"Unknown checkpoint stage: {info['stage']}")
    # JSON normalizes dataclass tuples to lists. Resume must preserve the algorithm.
    if info["config"] != json.loads(json.dumps(asdict(CONFIG))):
        raise ValueError(
            "Checkpoint configuration differs from CONFIG at the top of this script"
        )
    if not Path(info["input"]).is_file():
        raise FileNotFoundError(
            f"Prepared input required by checkpoint: {info['input']}"
        )
    if info["stage"] in ("images", "maps"):
        if not Path(info["encoding_file"]).is_file():
            raise FileNotFoundError(info["encoding_file"])
        if not all(Path(p).is_file() for p in info["frames"]):
            raise FileNotFoundError(
                "A reconstructed frame referenced by the checkpoint is missing"
            )
    required = {
        "slices": ("csm", "images"),
        "motion": ("encoding", "images"),
        "alignment": ("encoding",),
        "maps": ("raw", "denoised"),
    }
    if any(getattr(state, key) is None for key in required.get(info["stage"], ())):
        raise ValueError("Incomplete checkpoint")
    return info


# MR2 records these module/class names so a later run can load the checkpoint.
for data_class in (MotionGrid, EncodingState, ParameterMaps, VolumeFrame, Checkpoint):
    data_class.__module__ = "debug_proj_clean"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument(
        "--input", type=Path, help="Prepared k-space .mr2; run every stage"
    )
    start.add_argument(
        "--resume", type=Path, help="Intermediate .mr2 checkpoint from this script"
    )
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument(
        "--device", default="cuda:0", help="CUDA device, default cuda:0"
    )
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error(
            f"output directory already exists: {output}; choose a new directory"
        )
    state = None
    if args.resume is not None:
        args.resume = args.resume.expanduser().resolve()
        state = Checkpoint.from_mr2(args.resume)
        info = validate_checkpoint(state)
        input_path = Path(info["input"])
    else:
        input_path = args.input.expanduser().resolve()
        if not input_path.is_file():
            parser.error(f"input does not exist: {input_path}")
        info = dict(input=str(input_path), stage="input", step=0)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("This acquisition requires a CUDA GPU")
    torch.cuda.set_device(device)
    torch.set_num_threads(6)
    lightning.seed_everything(CONFIG.seed, workers=True)
    output.mkdir(parents=True)
    (output / "settings.json").write_text(
        json.dumps(
            dict(
                config=asdict(CONFIG),
                input=str(input_path),
                resume=str(args.resume) if args.resume else None,
                device=str(device),
                mr2_source=str(Path(mr2.__file__).resolve()),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                beta_applied=False,
                temporal_image_weight=0,
                gaussian_map_blur=0,
            ),
            indent=2,
        )
        + "\n"
    )
    kdata, kdata_frames = load_kspace(input_path)
    if state is not None:
        torch.set_rng_state(state.rng_cpu)
        torch.cuda.set_rng_state(state.rng_cuda)
    if state is None or info["stage"] in ("slices", "motion"):
        encoding, encoding_path = estimate_encoding(
            kdata, kdata_frames, output, state, info
        )
        state = None
        info = dict(
            input=str(input_path),
            stage="alignment",
            step=0,
            encoding_file=str(encoding_path),
        )
    elif info["stage"] == "alignment":
        encoding, encoding_path = state.encoding, args.resume
        info = dict(info, encoding_file=str(encoding_path))
        state = None
    else:
        encoding_path = Path(info["encoding_file"])
        encoding_checkpoint = Checkpoint.from_mr2(encoding_path)
        encoding = encoding_checkpoint.encoding
        del encoding_checkpoint
    step = info.get("step", 0)
    # A saved image stage resumes with fitting; a saved map stage advances the loop.
    if info["stage"] == "maps":
        step += 1
    while step <= CONFIG.outer_iterations:
        if info["stage"] != "images":
            prior = state.denoised if step > 0 else None
            frame_paths = reconstruct_series(
                kdata, kdata_frames, encoding, output, step, prior
            )
            del prior
            image_info = dict(
                input=str(input_path),
                stage="images",
                step=step,
                encoding_file=str(Path(encoding_path).resolve()),
                frames=frame_paths,
            )
            name = (
                "04_initial_images.mr2"
                if step == 0
                else f"06_loop_{step:02d}_images.mr2"
            )
            state, _ = checkpoint(output, name, image_info)
            info = state.info
        raw = fit_volume_maps(info["frames"], kdata_frames)
        denoised = denoise_maps(raw)
        name = "05_initial_maps.mr2" if step == 0 else f"06_loop_{step:02d}_maps.mr2"
        state, _ = checkpoint(
            output, name, dict(info, stage="maps"), raw=raw, denoised=denoised
        )
        del raw, denoised
        info = state.info
        step += 1
        cleanup_cuda()
    final_maps = state.denoised
    save_mr2(final_maps, output / "final_maps.mr2")
    (output / "complete.json").write_text(
        json.dumps(
            dict(
                status="complete",
                outer_iterations=CONFIG.outer_iterations,
                final_maps=str(output / "final_maps.mr2"),
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Complete: {output / 'final_maps.mr2'}", flush=True)


if __name__ == "__main__":
    main()
