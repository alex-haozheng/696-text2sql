#!/bin/bash
#SBATCH --job-name=vram40
#SBATCH --output=log/beta3-lr55_%j.out
#SBATCH --error=log/beta3-lr55_%j.err
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=16
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=[vram40]

#incorrectly set up environment, e.g. changing env variable CUDA_VISIBLE_DEVICES after program start. Setting the available devices to be zero.

dev_path='./output/'
db_root_path='./data/dev_databases/'
YOUR_API_KEY='YOUR_API_KEY'
# Choose the engine to run, e.g. gpt-4, gpt-4-32k, gpt-4-turbo, gpt-35-turbo, GPT35-turbo-instruct
engine='gpt-4-turbo'
beta=7


eval_path='/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/llm/exp_result/minidev_sqlite.json' # _sqlite.json, _mysql.json, _postgresql.json

# eval_path='/work/pi_wenlongzhao_umass_edu/29/users/rahulsaxena/BIRD_org/BIRD_org/train.json' # _sqlite.json, _mysql.json, _postgresql.json
# train_path="/work/pi_wenlongzhao_umass_edu/29/users/rahulsaxena/BIRD_org/BIRD_org/train.json"
# train_tables_path="/work/pi_wenlongzhao_umass_edu/29/users/rahulsaxena/BIRD_org/BIRD_org/train_tables.json"

adapter_path="/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/dpo_fine_tuning/beta_7e-1/lr_5e-5/final_model"

use_knowledge='True'
mode='mini_dev' # dev, train, mini_dev
cot='True'
# Choose the number of threads to run in parallel, 1 for single thread
num_threads=16

# Choose the SQL dialect to run, e.g. SQLite, MySQL, PostgreSQL
# PLEASE NOTE: You have to setup the database information in table_schema.py 
# if you want to run the evaluation script using MySQL or PostgreSQL
sql_dialect='SQLite'

# Choose the output path for the generated SQL queries
data_output_path="../exp_result/dpo_output/beta_${beta}"
data_kg_output_path='./exp_result/turbo_output_kg/'

echo "generate $engine batch, run in $num_threads threads, with knowledge: $use_knowledge, with chain of thought: $cot"
python -u ../src/gpt_request.py   --mode ${mode} \
 --eval_path ${eval_path} --data_output_path ${data_output_path} --use_knowledge ${use_knowledge} \
 --chain_of_thought ${cot} --num_processes ${num_threads} --sql_dialect ${sql_dialect} \
 --adapter_path ${adapter_path}


# python -u ../src/gpt_request_train.py   --mode ${mode} \
#  --data_output_path ${data_output_path} --use_knowledge ${use_knowledge} \
#  --num_processes ${num_threads} --sql_dialect ${sql_dialect} \
#  --train_json ${train_path} \
#  --train_tables_json ${train_tables_path} \


