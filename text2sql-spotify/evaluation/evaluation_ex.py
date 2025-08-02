import sys
import argparse
import multiprocessing as mp
from func_timeout import func_timeout, FunctionTimedOut
import json
import random
from scipy import stats
import numpy as np
# import concurrent.futures
# import sys
# from concurrent.futures import TimeoutError


from evaluation_utils import (
    load_jsonl,
    execute_sql,
    package_sqls,
    sort_results,
    print_data,
)

def result_callback(result):
    print("calling result_callback", result)
    exec_result.append(result)

def sort_key(x):
    return json.dumps(x, sort_keys=True)

def preprocess_result(res):
    return sorted(res, key=sort_key)

# TODO: change this
def calculate_ex(predicted_res, ground_truth_res, is_multi, num_candidates=1):
    sorted_ground_truth = preprocess_result(ground_truth_res)
    if is_multi:
        n_iter = 1
        sorted_predicted_lst = [preprocess_result(pred) if pred is not None else None for pred in predicted_res]
        
        ex_scores = [0]*n_iter

        for i in range(n_iter):
            res_batch = random.sample(list(sorted_predicted_lst), num_candidates)
            total_ex = 0
            for res in res_batch:
                if res == sorted_ground_truth:
                    total_ex += 1
            ex_scores[i] = total_ex / num_candidates
                    
        return np.mean(ex_scores)
    
    return int(preprocess_result(predicted_res) == sorted_ground_truth)

def execute_model(
    predicted_sql, ground_truth, db_place, idx, q_id, num_candidates, meta_time_out, sql_dialect 
):
    try:
        res = func_timeout(
            meta_time_out,
            execute_sql,
            args=(predicted_sql, ground_truth, num_candidates, db_place, sql_dialect, calculate_ex, q_id),
        )
    except KeyboardInterrupt:
        sys.exit(0)
    except FunctionTimedOut:
        result = [(f"timeout",)]
        print("TIMEOUT OCCURREEDDDD") # still occurrs in some threadsd (unfortunate)
        res = 0
    except Exception as e:
        result = [(f"error",)]  # possibly len(query) > 512 or not executable
        res = 0
    
    result = {"sql_idx": idx, "res": res}
    return result


def run_sqls_parallel(
    sqls, db_places, q_id, num_candidates=1, num_cpus=1, meta_time_out=30.0, sql_dialect="SQLite"
):
    pool = mp.Pool(processes=num_cpus)
    for i, sql_pair in enumerate(sqls):

        predicted_sql, ground_truth = sql_pair
        pool.apply_async(
            execute_model,
            args=(
                predicted_sql,
                ground_truth,
                db_places[i],
                i,
                q_id[i],
                num_candidates,
                meta_time_out,
                sql_dialect
            ),
            callback=result_callback,
        )
    pool.close()
    pool.join()


def compute_acc_by_diff(exec_results, diff_json_path):
    num_queries = len(exec_results)
    results = [res["res"] for res in exec_results]

    contents = load_jsonl(diff_json_path)

    simple_results, moderate_results, challenging_results = [], [], []

    for i, content in enumerate(contents):
        if content["difficulty"] == "simple":
            simple_results.append(exec_results[i]["res"])
            
        if content["difficulty"] == "moderate":
            moderate_results.append(exec_results[i]["res"])

        if content["difficulty"] == "challenging":
            try:
                challenging_results.append(exec_results[i]["res"])
            except:
                print(i)


    simple_acc = sum(simple_results) / len(simple_results)
    moderate_acc = sum(moderate_results) / len(moderate_results)
    challenging_acc = sum(challenging_results) / len(
        challenging_results
    )
    all_acc = sum(results) / num_queries

    count_lists = [
        len(simple_results),
        len(moderate_results),
        len(challenging_results),
        num_queries,
    ]

    return (
        simple_acc * 100,
        moderate_acc * 100,
        challenging_acc * 100,
        all_acc * 100,
        count_lists,
    )


if __name__ == "__main__":
    args_parser = argparse.ArgumentParser()
    args_parser.add_argument(
        "--predicted_sql_path", type=str, required=True, default=""
    )
    args_parser.add_argument("--ground_truth_path", type=str, required=True, default="")
    args_parser.add_argument("--num_candidates", type=int, required=True, default=1)
    args_parser.add_argument("--num_cpus", type=int, default=1)
    args_parser.add_argument("--meta_time_out", type=float, default=30.0)
    args_parser.add_argument("--diff_json_path", type=str, default="")
    args_parser.add_argument("--sql_dialect", type=str, default="SQLite")
    args_parser.add_argument("--output_log_path", type=str, default="SQLite")
    args = args_parser.parse_args()
    exec_result = []


    # print(f"{args.num_candidates=}")
    pred_queries, db_paths, q_ids = package_sqls(
        args.predicted_sql_path,
        mode='pred'
    )
    # generate ground truth sqls:
    gt_queries, db_paths_gt, gt_q_ids = package_sqls(
        args.ground_truth_path,
        mode="gt",
    )
    print("finished parsing SQL queries")

    query_pairs = list(zip(pred_queries, gt_queries))

    run_sqls_parallel(
        query_pairs,
        db_places=db_paths_gt,
        q_id=gt_q_ids,
        num_candidates=args.num_candidates,
        num_cpus=args.num_cpus,
        meta_time_out=args.meta_time_out,
        sql_dialect=args.sql_dialect
    )
    
    # sorting list of dictionary
    exec_result = sort_results(exec_result)
    print("length of results", len(exec_result))
    print("starting to calculate EX!!!")
    (
        simple_acc, 
        moderate_acc, 
        challenging_acc, 
        acc,
        count_lists
    ) = compute_acc_by_diff(exec_result, args.diff_json_path)
    
    score_lists = [simple_acc, moderate_acc, challenging_acc, acc] 
    print_data(score_lists, count_lists, metric="EX",result_log_file=args.output_log_path)
    
    print(
        "==========================================================================================="
    )
    print(f"Finished EX evaluation for {args.sql_dialect} on Mini Dev set")
    print("\n\n")
