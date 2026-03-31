#!/bin/bash
#SBATCH --job-name=lin-nanogpt-train
#SBATCH --partition=students
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out

source ~/miniforge3/etc/profile.d/conda.sh
conda activate st1

cd ~/workspace/StdTrans

python trainlin.py config/trainlin_shakespeare_char.py 

