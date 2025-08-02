#!/bin/bash
#SBATCH --output=results/dpo_job_%j.out
#SBATCH --error=results/dpo_job_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-gpu=32G
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --gres=gpu:1


db_root_path='../sqlite/dev_databases/'
num_cpus=8
meta_time_out=30.0
num_candidates=1
beta=5
lr=5

# ************************* #
predicted_sql_path='/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/llm/exp_result/dpo_output/llama3b_dpo_mini_dev_b5_lr5_SQLite.json' # Replace with your predict sql json path
sql_dialect="SQLite"
# ************************* #

# DO NOT CHANGE THIS
# Extract the base filename without extension

# base_name=$(basename "$predicted_sql_path" .json)

base_name=$(basename "$predicted_sql_path" .json | cut -d'_' -f1)

# Define the output log path
# output_log_path="../eval_result/${base_name}.txt"
output_log_path="../evaluation/results/dpo-candidates/${base_name}_${beta}_${lr}.txt"

case $sql_dialect in
  "SQLite")
    diff_json_path="/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/llm/exp_result/minidev_diff_sqlite.jsonl"
    ground_truth_path="/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/llm/exp_result/minidev_sqlite.json"
    ;;
  "PostgreSQL")
    diff_json_path=""
    ground_truth_path=""
    ;;
  "MySQL")
    diff_json_path=""
    ground_truth_path=""
    ;;
  *)
    echo "Invalid SQL dialect: $sql_dialect"
    exit 1
    ;;
esac
# DO NOT CHANGE THIS

# Output the set paths
echo "Differential JSON Path: $diff_json_path"
echo "Ground Truth Path: $ground_truth_path"


echo "starting to compare with knowledge for ex, sql_dialect: ${sql_dialect}"
python -u ./evaluation_ex.py  --predicted_sql_path ${predicted_sql_path}  \
--ground_truth_path ${ground_truth_path} --num_cpus ${num_cpus} --output_log_path ${output_log_path} \
--diff_json_path ${diff_json_path} --meta_time_out ${meta_time_out}  --sql_dialect ${sql_dialect} \
--num_candidates ${num_candidates}

# python -u ./evaluation_f1.py  --predicted_sql_path ${predicted_sql_path}  \
# --ground_truth_path ${ground_truth_path} --num_cpus ${num_cpus} --output_log_path ${output_log_path} \
# --diff_json_path ${diff_json_path} --meta_time_out ${meta_time_out}  --sql_dialect ${sql_dialect}

# python -u ./evaluation_ves.py  --predicted_sql_path ${predicted_sql_path}  \
# --ground_truth_path ${ground_truth_path} --num_cpus ${num_cpus} --output_log_path ${output_log_path} \
# --diff_json_path ${diff_json_path} --meta_time_out ${meta_time_out}  --sql_dialect ${sql_dialect}
