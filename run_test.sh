#!/bin/bash
#SBATCH --output=test_%j.out
#SBATCH --error=test_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-gpu=16G
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --gres=gpu:1

lr=1e-5
beta=3e-1

output_path="/work/pi_wenlongzhao_umass_edu/29/users/azheng/beta_${beta}/lr_${lr}"

python -u temp.py --lr ${lr} --beta ${beta} \
  --output_path ${output_path}