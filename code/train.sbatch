#!/bin/bash
#SBATCH --job-name=niqi
#SBATCH --gres=gpu:H100:4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=niqi_%j.log
set -euo pipefail

# Submit from the project root. Slurm copies the script to a spool directory.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
input=${1:?Pass a prepared MR2 file as the first argument}
[[ -f "$input" ]] || { echo "Missing input $input" >&2; exit 1; }
python=${PYTHON:-.venv/bin/python}
steps=${STEPS:-20000}
samples=${NMC:-1536}
seed=${SEED:-1}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset CUDA_LAUNCH_BLOCKING
gpus=$("$python" -c 'import torch; print(torch.cuda.device_count())')
(( gpus > 0 )) || { echo "No visible GPUs" >&2; exit 1; }
script=code/train.py
if (( gpus > 1 )); then script=code/train_multigpu.py; fi
dataset=$(basename "$input" .mr2)
output="runs/${dataset}_niqi_${gpus}gpu_${steps}_mc${samples}_seed${seed}_${SLURM_JOB_ID}"
echo "Input $input, output $output"
exec "$python" "$script" --input "$input" --steps "$steps" --n-mc "$samples" --seed "$seed" --output "$output"
