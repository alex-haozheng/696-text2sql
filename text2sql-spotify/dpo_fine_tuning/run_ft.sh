#!/bin/bash
#SBATCH --job-name=full_dpo
#SBATCH --output=logs/test_%j.log
#SBATCH --error=logs/test_%j.err
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=86G
#SBATCH --nodes=1
#SBATCH --time=12:00:00
#SBATCH --constraint=vram32|vram40

lr=1e-3
beta=3e-1

output_path="/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/dpo_fine_tuning/beta_${beta}/lr_${lr}"

base_model_path="/datasets/ai/llama3/hub/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95"

peft_model_path="/work/pi_wenlongzhao_umass_edu/29/users/rahulsaxena/models/llama-3B-merged"

dataset_path="/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/dpo_pair_generation/results/llama3b_dpo_pairs2_SQLite.json"

python -u dpo_trainer.py --lr ${lr} --beta ${beta} \
  --output_dir ${output_path} \
  --base_model_path ${base_model_path} \
  --peft_model_path ${peft_model_path} --dataset_path ${dataset_path}