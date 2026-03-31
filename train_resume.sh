#!/bin/bash
#SBATCH --job-name=gla-nanogpt-train
#SBATCH --partition=students
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out

source ~/miniforge3/etc/profile.d/conda.sh
conda activate st1

cd ~/workspace/StdTrans

python traingla.py config/traingla_shakespeare_char.py 

