# Neural Implicit Quantitative Imaging

This repository contains the [Pulseq sequences](sequence/) and [ISMRM 2024 abstract](docs/niqi.pdf)
for *Neural Implicit Quantitative Imaging* (Zimmermann et al.), together with
reconstruction code for cardiac T1 mapping from rotated or translated stacks.

## Reconstruction environment

The reconstruction scripts use Python 3.12, PyTorch 2.11 with CUDA, NumPy, SciPy,
h5py, einops, Matplotlib, Pillow, tqdm and Lightning. Training also uses Weights
& Biases in offline mode by default. Pass `--wandb disabled` for local files only.

Two dependencies need particular versions.

- [MRtwo](https://github.com/fzimmermann89/mr2/tree/85ad324a676ae87155b2f3ba4c9784112527da24)
  provides the `mr2` import. The classical reconstruction used a local fix for
  TV weights on CUDA. The upstream [device fix](https://github.com/fzimmermann89/mr2/commit/2e9244e4c8e519fd432472839176aa2ae392a814)
  addresses the same issue. The published combination has not been tested end to end.
- Build the [tiny-cuda-nn PyTorch bindings](https://github.com/NVlabs/tiny-cuda-nn/tree/749dd70c5afc5a9dadb85e5652ed65d55e0ba187/bindings/torch)
  with `TCNN_HALF_PRECISION=0`. The trainer checks for FP32 networks at startup.

The sequence scripts use PyPulseq. They can be run separately from reconstruction.

## Prepare a scan

Run commands from the repository root. Store local acquisitions in `data/`.
Git ignores the data and run outputs. Each raw acquisition directory must contain
`ismrmrd/*.h5` and matching Siemens ECG logs in `ecgFiles/`. Preparation pairs
files in natural filename order. Check that the order matches the acquisition times.

```bash
python code/prepare.py --input data/example/raw/rotated --output data/example/prepared/rotated.mr2
```

The loader expects 456 spokes per slice and equal stack counts across orientations.
It estimates cardiac phase, assigns inversion times, compresses the data to eight
coils and records the input pairs in a JSON file beside the prepared data.

## Reconstruct a scan

Use the same prepared file for each method and a new output directory for every run.

```bash
input=data/example/prepared/rotated.mr2
python code/classical.py --input "$input" --output runs/example_classical
python code/train.py --input "$input" --output runs/example_niqi
```

For translated stacks, prepare the translated acquisition separately and pass its
MR2 file to either method. Classical reconstruction skips the orientation alignment
stage for a single orientation and still aligns individual stacks.

NIQI uses 500 initialization steps followed by 20,000 training steps with six
spokes per batch and 1,536 Monte Carlo samples per readout. The first 1,000
training steps update motion only. Affine refinement and T1 smoothing start at
step 5,000. See [model.py](code/model.py) for the field and optimizer settings.

To split a run across all visible GPUs, use `code/train_multigpu.py` with the
same arguments as `code/train.py`. The Slurm script selects an entry point from
the allocated GPUs. It uses `.venv/bin/python` unless `PYTHON` is set.
Adjust the GPU request and partition for your cluster.

```bash
sbatch code/train.sbatch data/example/prepared/rotated.mr2
```

Classical reconstruction writes `final_maps.mr2` and intermediate checkpoints.
Use `--resume` in place of `--input` for a classical checkpoint and keep the
referenced files in place. NIQI saves `checkpoint.pt`, settings, timings and
diagnostics. Its field checkpoints do not include optimizer state.
