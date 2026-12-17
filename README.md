**Neural Implicit Quantitative Imaging (NIQI)** reconstructs 3D cardiac T1 maps from rotated or translated stacks of thick slices ([Zimmermann et al., ISMRM 2024](docs/niqi.pdf)).

This repository includes [Pulseq sequences](sequence/) and [code for NIQI and classical reconstruction](code/).

![Sparse inversion times and thick slices from multiple orientations provide the data for 3D cardiac parameter maps.](docs/overview.png)

Place ISMRMRD files (`.h5`) in `data/scan/ismrmrd/` and matching Siemens ECG logs (`.ecg`) in `data/scan/ecgFiles/`. Files are paired in natural filename order.

```bash
python code/prepare.py --input data/scan --output data/scan.mr2
python code/train.py --input data/scan.mr2 --output runs/niqi
python code/classical.py --input data/scan.mr2 --output runs/classical
```

Preprocessing corrects a slice phase slope of 0.731°/mm for both stack geometries. For other protocols, adjust `slice_phase_deg_per_mm` in [prepare.py](code/prepare.py) or set it to zero.

For multiple GPUs, use `code/train_multigpu.py` with the same arguments as `code/train.py`.
