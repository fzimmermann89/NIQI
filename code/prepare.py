#!/usr/bin/env python3
"""Prepare rotated or translated stack k-space and ECG timing for reconstruction.

Read ISMRMRD files from input/ismrmrd/ and ECG recordings from input/ecgFiles/.
Compress the coils, correct slice phase and export KData to --output.
The reconstruction script centers the geometry."""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from mr2.data import KData
from mr2.data.traj_calculators import KTrajectoryRadial2D
from mr2.utils import unsqueeze_left
from scipy.signal import butter, filtfilt, find_peaks
from tqdm import tqdm


@dataclass(frozen=True)
class Config:
    spokes: int = 456
    inversion_delay_s: float = 0.020
    compressed_coils: int = 8
    slice_phase_deg_per_mm: float = 0.731149207123349
    matrix_size: int = 480
    field_of_view_m: float = 0.64


CONFIG = Config()


def sort_human(items):
    def convert(text):
        return float(text) if text.isdigit() else text

    def alphanum(key):
        return [convert(c) for c in re.split(r"([-+]?[0-9]*\.?[0-9]*)", str(key))]

    return sorted(items, key=alphanum)


def read_ecg_data_siemens(
    ecg_file: str,
    bandpass_cutoff: tuple[float, float] = (2.0, 10.0),
    order: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    with open(ecg_file) as f:
        content = f.read()
    t_start = float(re.search(r"LogStartMDHTime\s*:\s*(\d+)", content).group(1))
    t_stop = float(re.search(r"LogStopMDHTime\s*:\s*(\d+)", content).group(1))
    data = content[content.find("5002") : content.find("5003")]
    sig = np.array(re.findall(r"\d+", data), dtype=np.float64)
    t = np.linspace(t_start * 1e-3, t_stop * 1e-3, sig.size)

    noise = np.where(sig > 4095)[0]
    valid = np.where(sig <= 4095)[0]
    sig[noise] = np.interp(noise, valid, sig[valid])
    fs = 1000.0 * (sig.size - 1) / (t_stop - t_start)
    lo, hi = bandpass_cutoff
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    sig = filtfilt(b, a, sig)
    sig = sig - sig.mean()

    return torch.tensor(t, dtype=torch.float64), torch.tensor(
        sig.copy(), dtype=torch.float32
    )


def matching_ecg_files(ecg_root: Path, n_files: int):
    candidates = [ecg_root, *sorted(p for p in ecg_root.iterdir() if p.is_dir())]
    for candidate in candidates:
        ecgfiles = sort_human(candidate.glob("*.ecg"))
        if len(ecgfiles) == n_files:
            return ecgfiles
    return sort_human(ecg_root.rglob("*.ecg"))


def read_ecg(fnecg, mrtime):
    t_ecg, sig_ecg = read_ecg_data_siemens(fnecg)
    # Detect peaks over the full ECG log, as in the original preparation.
    if mrtime.min() < t_ecg.min() - 5e-3:
        raise ValueError(
            f"ECG data does not cover the entire acquisition time range. mrtime.min() < t_ecg.min(): {mrtime.min()} < {t_ecg.min()}"
        )
    if mrtime.max() > t_ecg.max() + 5e-3:
        raise ValueError(
            f"ECG data does not cover the entire acquisition time range. mrtime.max() > t_ecg.max(): {mrtime.max()} > {t_ecg.max()}"
        )
    rpeak_idx, _ = find_peaks(sig_ecg - sig_ecg.mean(), distance=400, prominence=200.0)
    peaktimes = t_ecg[rpeak_idx]
    ecg_at_acq = torch.tensor(
        np.interp(mrtime.ravel(), t_ecg, sig_ecg), dtype=torch.float32
    ).reshape(mrtime.shape)
    peaktimes = peaktimes[peaktimes > mrtime.min()]
    if len(peaktimes) < 3:
        raise ValueError(f"Too few usable ECG peaks in {fnecg}")
    rr = peaktimes.diff()
    beats = torch.cat([torch.zeros(1), ((rr / rr.median()).round())]).cumsum(0)
    m, c = np.polyfit(beats, peaktimes, 1)
    peaktimes = peaktimes[(peaktimes - (m * beats + c)).abs() < 0.4 * m].clone()
    if len(peaktimes) < 3:
        raise ValueError(f"Too few usable ECG peaks in {fnecg}")
    rr = peaktimes.diff()
    beats = torch.cat([torch.zeros(1), torch.clamp((rr / m).round(), min=1).cumsum(0)])
    idx = (torch.searchsorted(peaktimes, mrtime.flatten(-4)) - 1).clamp(
        0, len(peaktimes) - 2
    )
    u = (mrtime.flatten(-4) - peaktimes[idx]) / (peaktimes[idx + 1] - peaktimes[idx])
    phase = (beats[idx] + u * (beats[idx + 1] - beats[idx])) + 1
    phase = phase.reshape_as(mrtime).float()
    return (phase, ecg_at_acq)


def correct_slice_phase(k: KData):
    """Remove the protocol-specific phase ramp from uncorrected k-space in place."""
    # Project scanner positions before centering. Subtract only one common
    # phase to preserve the offsets between different slice orientations.
    acq = k.header.acq_info
    offset_mm = acq.orientation(acq.position, inverse=True).z * 1000
    phase = torch.deg2rad((offset_mm - offset_mm.mean()) * CONFIG.slice_phase_deg_per_mm)
    k.data.mul_(torch.exp(-1j * phase))


def load_data(path: Path):
    ismrmrd_path = path / "ismrmrd"
    datafiles = sort_human(ismrmrd_path.glob("*.h5"))
    if not datafiles:
        raise FileNotFoundError(f"No matching ISMRMRD files found in {ismrmrd_path}")
    ecgfiles = matching_ecg_files(path / "ecgFiles", len(datafiles))
    if len(datafiles) != len(ecgfiles):
        raise ValueError(
            f"Expected matching h5/ecg files, got {len(datafiles)} h5 and {len(ecgfiles)} ecg"
        )

    ks = []
    for fn, fnecg in tqdm(
        list(zip(datafiles, ecgfiles, strict=True)), desc="reading ISMRMRD"
    ):
        k = KData.from_file(fn, KTrajectoryRadial2D())

        k.header.acq_info.user.float0, k.header.acq_info.user.float3 = read_ecg(
            fnecg, k.header.acq_info.acquisition_time_stamp
        )
        tau_s = CONFIG.inversion_delay_s
        if k.data.shape[-2] != CONFIG.spokes:
            raise ValueError(
                f"Expected {CONFIG.spokes} spokes, got {k.data.shape[-2]} in {fn}"
            )
        inversion_time = unsqueeze_left(
            torch.as_tensor(k.header.echo_spacing, dtype=torch.float32)
            * torch.arange(CONFIG.spokes, dtype=torch.float32)
            + tau_s,
            3,
        ).unsqueeze(-1)
        k.header.acq_info.user.float1 = inversion_time
        ks.append(k)
    k = ks[0].stack(*ks[1:])
    orientation = k.header.acq_info.orientation.as_matrix().float()
    orientation = orientation.expand(k.data.shape[0], *orientation.shape[1:]).reshape(
        k.data.shape[0], -1, 3, 3
    )[:, 0]
    _, rotation_labels, orientation_counts = torch.unique(
        torch.round(orientation.reshape(k.data.shape[0], 9), decimals=5),
        dim=0,
        return_inverse=True,
        return_counts=True,
    )
    if not torch.all(orientation_counts == orientation_counts[0]):
        raise ValueError(
            f"Expected equal stack counts per orientation, got {orientation_counts.tolist()}"
        )
    n_rotations = len(orientation_counts)
    k = k[rotation_labels.argsort(stable=True)].rearrange(
        "(rotation stack) slice ... -> rotation stack slice ...", rotation=n_rotations
    )
    k = k._reduce_repeats_()
    rotation_idx = torch.arange(k.data.shape[0], dtype=torch.int64).reshape(
        -1, 1, 1, 1, 1, 1, 1
    )
    stack_idx = torch.arange(k.data.shape[1], dtype=torch.int64).reshape(
        1, -1, 1, 1, 1, 1, 1
    )
    slice_idx = torch.arange(k.data.shape[2], dtype=torch.int64).reshape(
        1, 1, -1, 1, 1, 1, 1
    )
    k.header.acq_info.idx.user0 = rotation_idx
    k.header.acq_info.idx.user1 = stack_idx
    k.header.acq_info.idx.slice = slice_idx
    k.header.encoding_matrix.x = CONFIG.matrix_size
    k.header.encoding_matrix.y = CONFIG.matrix_size
    k.header.recon_matrix.x = CONFIG.matrix_size
    k.header.recon_matrix.y = CONFIG.matrix_size
    k.header.recon_fov.x = CONFIG.field_of_view_m
    k.header.recon_fov.y = CONFIG.field_of_view_m
    k.header.encoding_fov.z = CONFIG.field_of_view_m
    k.header.encoding_fov.x = CONFIG.field_of_view_m
    k.header.encoding_fov.y = CONFIG.field_of_view_m
    walltime = (
        k.header.acq_info.acquisition_time_stamp
        - k.header.acq_info.acquisition_time_stamp.min()
    ).float()
    k.header.acq_info.user.float2 = walltime
    k.header.trajectory = "radial"
    k = k.compress_coils(CONFIG.compressed_coils)
    correct_slice_phase(k)
    return k


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Acquisition directory containing ismrmrd/ and ecgFiles/",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New prepared k-space .mr2 file"
    )
    args = parser.parse_args()
    source = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not (source / "ismrmrd").is_dir() or not (source / "ecgFiles").is_dir():
        parser.error("input must contain ismrmrd/ and ecgFiles/ directories")
    if output.suffix != ".mr2":
        parser.error("output must end in .mr2")
    metadata = output.with_suffix(".json")
    if output.exists() or metadata.exists():
        parser.error(f"output already exists: {output} or {metadata}")
    output.parent.mkdir(parents=True, exist_ok=True)
    kdata = load_data(source)
    if not torch.isfinite(kdata.data).all():
        raise ValueError("Prepared k-space contains non-finite values")
    temporary = output.with_suffix(".partial.mr2")
    kdata.save_as_mr2(temporary)
    temporary.rename(output)
    files = sort_human((source / "ismrmrd").glob("*.h5"))
    ecg = matching_ecg_files(source / "ecgFiles", len(files))
    metadata.write_text(
        json.dumps(
            dict(
                input=str(source),
                output=str(output),
                config=asdict(CONFIG),
                file_pairs=[
                    dict(ismrmrd=str(k), ecg=str(e))
                    for k, e in zip(files, ecg, strict=True)
                ],
                shape=list(kdata.data.shape),
                geometry_centered=False,
                header_fields={
                    "float0": "unwrapped cardiac phase",
                    "float1": "inversion time (s)",
                    "float2": "elapsed acquisition time (s)",
                    "float3": "ECG signal",
                },
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {output} with shape {tuple(kdata.data.shape)}", flush=True)


if __name__ == "__main__":
    main()
