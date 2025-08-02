import sys
import argparse
import os
import multiprocessing as mp
from func_timeout import func_timeout, FunctionTimedOut
import json
import random
import numpy as np
import time
import glob

sys.path.append('/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/evaluation')
# sys.path.append('/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/llm/src')

from evaluation_utils import (
    package_sqls,
    get_dpo_pair, # gets the prompt, goodpair, badpair of each candidate list
    connect_db
)

def result_callback(result):
    print("CALLBACK FUNCTION", result, flush=True)
    # if result:
    #     exec_result.append(result)
        
    #NOTE: uncomment this
    output_path = (
        args.data_output_path
        + args.mode
        + "_dpo_pairs2"
        + "_"
        + args.sql_dialect
        + ".json"
    )
    if not result:
        return
    # Step 1: Read existing contents
    if os.path.exists(output_path):
        with open(output_path, "r", encoding="utf-8") as f:
            try:
                existing_data = json.load(f)
            except json.JSONDecodeError:
                existing_data = []
    else:
        existing_data = []

    # Step 2: Append new result
    if isinstance(existing_data, list):
        existing_data.append(result)
    else:
        existing_data = [existing_data, result]

    # Step 3: Overwrite the file with updated data
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(existing_data, f, indent=4)

    print('finished writing to file from callback')

def clean_abnormal(input):
    input = np.asarray(input)
    processed_list = []
    mean = np.mean(input, axis=0)
    std = np.std(input, axis=0)
    for x in input:
        if x < mean + 3 * std and x > mean - 3 * std:
            processed_list.append(x)
    return processed_list

def execute_sql(sql, sql_dialect, db_path, return_time=False):
    # Connect to the database
    conn = connect_db(sql_dialect, db_path)
    print('VES: connected to the database!')
    cursor = conn.cursor()
    start_time = time.time()
    cursor.execute(sql)
    print('VES: finished executing')
    res = cursor.fetchall()
    conn.close()  # Don't forget to close the connection!
    exec_time = time.time() - start_time
    print(f'time it took for one VES: {exec_time=}')
    if return_time:
        return exec_time

    return res


def iterated_execute_sql(
    predicted_sql, ground_truth, sql_dialect, db_path, iterate_num
):
    diff_list = []
    predicted_res = execute_sql(predicted_sql, sql_dialect, db_path)
    ground_truth_res = execute_sql(ground_truth, sql_dialect, db_path)
    reward = 0
    time_ratio = 0

    if int(sorted(predicted_res, key=json.dumps) == sorted(ground_truth_res, key=json.dumps)):
    
        for i in range(iterate_num):
            print(f'VES Iteration: {i}')
            predicted_time = execute_sql(
                predicted_sql, sql_dialect, db_path, return_time=True
            )
            ground_truth_time = execute_sql(
                ground_truth, sql_dialect, db_path, return_time=True
            )
            diff_list.append(ground_truth_time / predicted_time)
        processed_diff_list = clean_abnormal(diff_list)
        time_ratio = sum(processed_diff_list) / len(processed_diff_list)
    if time_ratio == 0:
        reward = 0
    elif time_ratio >= 2:
        reward = 1.25
    elif time_ratio >= 1 and time_ratio < 2:
        reward = 1
    elif time_ratio >= 0.5 and time_ratio < 1:
        reward = 0.75
    elif time_ratio >= 0.25 and time_ratio < 0.5:
        reward = 0.5
    else:
        reward = 0.25
    return reward

def execute_model(
    predicted_sql, ground_truth, db_table_map, db_place, knowledge, question, meta_time_out, sql_dialect 
):
    try:
        res = func_timeout(
            meta_time_out*10,
            get_dpo_pair,
            args=(predicted_sql, ground_truth, db_table_map, db_place, knowledge, question, iterated_execute_sql, sql_dialect),
        )
        # res = execute_cg_sql(predicted_sql, ground_truth, num_candidates, db_place, sql_dialect, calculate_ex_soft, q_id)
    except KeyboardInterrupt:
        sys.exit(0)
    except FunctionTimedOut:
        result = [(f"timeout",)]
        print("TIMEOUT OCCURREEDDDD") # still occurrs in some process (unfortunate)
        return None
    except Exception as e:
        result = [(f"error",)]  # possibly len(query) > 512 or not executable
        print(f'error: {e}')
        return None
    
    #TODO: return the candidate pair here
    result = {
        'messages': {'role': 'user', 'content': res[0]},
        'chosen': {'role': 'assistant', 'content': res[1]},
        'rejected': {'role': 'assistant', 'content': res[2]}
    }
    return result


def run_sqls_parallel(
    sqls, db_places, db_table_map, knowledge_lst, question_list, num_cpus=1, meta_time_out=30.0, sql_dialect="SQLite"
):
    print(f"Starting parallelization work")
    pool = mp.Pool(processes=num_cpus)
    for i, sql_pair in enumerate(sqls):
        # print(f"Generating pairs on {i}th sql pair!!", flush=True)
        predicted_sql, ground_truth = sql_pair
        pool.apply_async(
            execute_model,
            args=(
                predicted_sql,
                ground_truth,
                db_table_map,
                db_places[i],
                knowledge_lst[i],
                question_list[i],
                meta_time_out,
                sql_dialect
                
            ),
            callback=result_callback,
        )
    pool.close()
    pool.join()
    
def new_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)

def generate_sql_file(output_lst, output_path=None):
    if output_path:
        directory_path = os.path.dirname(output_path)
        new_directory(directory_path)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(output_lst, f, indent=4)


if __name__ == "__main__":
    args_parser = argparse.ArgumentParser()
    args_parser.add_argument("--predicted_sql_path", type=str, required=True)
    args_parser.add_argument("--train_json", required=True)
    args_parser.add_argument("--train_tables_json", required=True)
    args_parser.add_argument("--num_cpus", type=int, default=1)
    args_parser.add_argument("--data_output_path", type=str)
    args_parser.add_argument("--mode", type=str)
    args_parser.add_argument("--meta_time_out", type=float, default=30.0)
    args_parser.add_argument("--sql_dialect", type=str, default="SQLite")
    args = args_parser.parse_args()
    exec_result = []
    
    print("Populating the table map...")

    with open(args.train_tables_json, 'r') as f:
        train_schema_data = json.load(f)

    db_table_map = {entry["db_id"]: entry for entry in train_schema_data}
    
    print("Loading the predicted and ground-truth sqls...")
    # generate the predicted sql
    pred_queries, db_paths, q_ids = package_sqls(
        args.predicted_sql_path,
        mode='pred'
    )
    # generate ground truth sqls:
    gt_queries, db_paths_gt, question_list, knowledge_lst = package_sqls(
        args.train_json,
        mode="dpo",
    )
    
    print("finished parsing SQL queries")
    
    #NOTE: index here to do subproblems
    query_pairs = list(zip(pred_queries, gt_queries))
    
    print("length of query pairs: ", len(query_pairs))
    
    run_sqls_parallel(
        query_pairs,
        db_places=db_paths_gt,
        db_table_map=db_table_map,
        knowledge_lst=knowledge_lst,
        question_list=question_list,
        num_cpus=args.num_cpus,
        meta_time_out=args.meta_time_out,
        sql_dialect=args.sql_dialect
    )
    print("Finished generating all dpo-pairs", flush=True)
    #TODO: generate the file
    # exit(1)
    # output_name = (
    #     args.data_output_path
    #     + args.mode
    #     + "_"
    #     + "dpo_pairs2"
    #     + "_"
    #     + args.sql_dialect
    #     + ".json"
    # )
    
    # generate_sql_file(output_lst=exec_result, output_path=output_name)
    # generate_sql_file(output_path=output_name)
    
    print("Finished generating DPO pairs")
