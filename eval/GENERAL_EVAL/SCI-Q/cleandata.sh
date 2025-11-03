#!/bin/bash
#SBATCH -p q_intel_share_L20
#SBATCH -n 2
#SBATCH --gpus=2
#SBATCH -o data_clean.out
#SBATCH --job-name=data_clean
#SBATCH --error=data_clean.err
export HF_ENDPOINT=https://hf-mirror.com
python cleandata.py