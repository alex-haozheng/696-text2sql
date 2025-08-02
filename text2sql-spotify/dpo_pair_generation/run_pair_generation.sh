#!/bin/bash
#SBATCH --job-name=dpo-pair
#SBATCH --output=log/dpopair_%j.out
#SBATCH --error=log/dpopair_%j.err
#SBATCH --time=8:00:00
#SBATCH --mem-per-cpu=64G
#SBATCH --cpus-per-task=16
#SBATCH --partition=cpu,cpu-preempt


num_cpus=16
meta_time_out=20.0

sql_dialect='SQLite'
mode='llama3b'
# change this once we have that file generated
sft_candidate_path="/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/llm/exp_result/dpo_cg/llama3b_sft_multi7_train_SQLite.json"

train_path="/work/pi_wenlongzhao_umass_edu/29/users/rahulsaxena/BIRD_org/BIRD_org/train.json"

# TESTING PURPOSES
# train_path="/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/llm/exp_result/minidev_sqlite.json"

# to retrieve the prompt again
train_tables_path="/work/pi_wenlongzhao_umass_edu/29/users/rahulsaxena/BIRD_org/BIRD_org/train_tables.json"

data_output_path='./results/'

# Run your Python script
python alex_pair_generation.py \
    --train_json ${train_path} \
    --train_tables_json ${train_tables_path} \
    --data_output_path ${data_output_path} --sql_dialect ${sql_dialect} --num_cpus ${num_cpus} \
    --meta_time_out ${meta_time_out} --predicted_sql_path ${sft_candidate_path} --mode ${mode}
