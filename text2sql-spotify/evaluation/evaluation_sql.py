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
    execute_sql_len,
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
    
    # TODO: fix to add num_candidate
    if is_multi: # list of list of results: results being tuples
        for prediction in predicted_res:
            # sort each inner list in predicted_res before comparison
            if sorted(prediction, key=sort_key) == sorted(ground_truth_res, key=sort_key):
                return 1
        return 0
    else:
        return int(sorted(predicted_res, key=sort_key) == sorted(ground_truth_res, key=sort_key))
    

def calculate_sql(predicted_lst, ground_truth, predicted_res, ground_truth_res, num_candidates):
    n_epoch = 10
    sorted_ground_truth = preprocess_result(ground_truth_res)
    sorted_predicted_lst = [preprocess_result(pred) if pred is not None else None for pred in predicted_res]
    
    ex_scores = [0]*n_epoch
    correct_sql_len_lst = [0]*n_epoch
    incorrect_sql_len_lst = [0]*n_epoch
    for i in range(n_epoch):
        correct_count = incorrect_count = 0
        correct_sql_len = incorrect_sql_len = 0 
        res_batch = random.sample(list(enumerate(sorted_predicted_lst)), num_candidates)
        for sql_id, res in res_batch:
            if res == sorted_ground_truth:
                ex_scores[i] = 1
                correct_count += 1
                correct_sql_len += abs(len(ground_truth)-len(predicted_lst[sql_id]))
            else:
                incorrect_count += 1
                incorrect_sql_len += abs(len(ground_truth)-len(predicted_lst[sql_id]))
        
        correct_sql_len_lst[i] = correct_sql_len / correct_count if correct_count else 0
        incorrect_sql_len_lst[i] = incorrect_sql_len / incorrect_count if incorrect_count else 0
    
    return sum(ex_scores)/n_epoch, sum(correct_sql_len_lst)/len(correct_sql_len_lst) if correct_sql_len_lst else 0, sum(incorrect_sql_len_lst)/len(incorrect_sql_len_lst) if incorrect_sql_len_lst else 0

def calculate_sft_ex(model, predicted_lst, ground_truth, predicted_res, ground_truth_res, num_candidates):
    n_epoch = 10
    sorted_ground_truth = preprocess_result(ground_truth_res)
    sorted_predicted_lst = [preprocess_result(pred) if pred is not None else None for pred in predicted_res]
    
    ex_scores = [0]*n_epoch
    correct_sm_scores = [0]*n_epoch
    incorrect_sm_scores = [0]*n_epoch
    seen = {}
    for i in range(n_epoch):
        correct_count = incorrect_count = 0
        correct_sm = incorrect_sm = 0 
        res_batch = random.sample(list(enumerate(sorted_predicted_lst)), num_candidates)
        for sql_id, res in res_batch:
            if sql_id not in seen:
                seen[sql_id] = calculate_embedding_score(model, [predicted_lst[sql_id], ground_truth])
            score = seen[sql_id]
            if res == sorted_ground_truth:
                ex_scores[i] = 1
                correct_count += 1
                correct_sm += score
            else:
                incorrect_count += 1
                incorrect_sm += score
        
        correct_sm_scores[i] = correct_sm / correct_count if correct_count else 0
        incorrect_sm_scores[i] = incorrect_sm / incorrect_count if incorrect_count else 0
    
    correct_sm_scores = [x for x in correct_sm_scores if x != 0]
    incorrect_sm_scores = [x for x in incorrect_sm_scores if x != 0]
    
    print(f"{correct_sm_scores=}\n")
    print(f"{incorrect_sm_scores=}\n")
    
    return sum(ex_scores)/n_epoch, sum(correct_sm_scores)/len(correct_sm_scores) if correct_sm_scores else -1, sum(incorrect_sm_scores)/len(incorrect_sm_scores) if incorrect_sm_scores else -1

def calculate_embedding_score(model, x):
    embeddings = model.encode(x)
    return model.similarity(embeddings, embeddings)[0][1]


def execute_model(
    predicted_sql, ground_truth, db_place, idx, q_id, num_candidates, meta_time_out, sql_dialect 
):
    try:
        res = func_timeout(
            meta_time_out,
            execute_sql_len,
            args=(predicted_sql, ground_truth, num_candidates, db_place, sql_dialect, calculate_sql, q_id),
        )
        # res = execute_cg_sql(predicted_sql, ground_truth, num_candidates, db_place, sql_dialect, calculate_ex_soft, q_id)
    except KeyboardInterrupt:
        sys.exit(0)
    except FunctionTimedOut:
        result = [(f"timeout",)]
        print("TIMEOUT OCCURREEDDDD") # still occurrs in some threadsd (unfortunate)
        res = 0, 0, 0
    except Exception as e:
        result = [(f"error",)]  # possibly len(query) > 512 or not executable
        res = 0, 0, 0
    
    result = {"sql_idx": idx, "res": res[0], "correct": res[1], "incorrect": res[2]}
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


def compute_acc_by_diff(exec_results, diff_json_path, result_log_file):
    num_queries = len(exec_results)
    results = [res["res"] for res in exec_results]
    correct_similarities = [res["correct"] for res in exec_results]
    incorrect_similarities = [res["incorrect"] for res in exec_results]
    contents = load_jsonl(diff_json_path)

    simple_results, moderate_results, challenging_results = [], [], []
    simple_correct_sims, moderate_correct_sims, challenging_correct_sims = [], [], []
    simple_incorrect_sims, moderate_incorrect_sims, challenging_incorrect_sims = [], [], []

    for i, content in enumerate(contents):
        if content["difficulty"] == "simple":
            simple_results.append(exec_results[i]["res"])
            if exec_results[i]["correct"] != -1:
                simple_correct_sims.append(exec_results[i]["correct"])
            if exec_results[i]["incorrect"] != -1:
                simple_incorrect_sims.append(exec_results[i]["incorrect"])

        if content["difficulty"] == "moderate":
            moderate_results.append(exec_results[i]["res"])
            if exec_results[i]["correct"] != -1:
                moderate_correct_sims.append(exec_results[i]["correct"])
            if exec_results[i]["incorrect"] != -1:
                moderate_incorrect_sims.append(exec_results[i]["incorrect"])

        if content["difficulty"] == "challenging":
            try:
                challenging_results.append(exec_results[i]["res"])
                if exec_results[i]["correct"] != -1:
                    challenging_correct_sims.append(exec_results[i]["correct"])
                if exec_results[i]["incorrect"] != -1:
                    challenging_incorrect_sims.append(exec_results[i]["incorrect"])
            except:
                print(i)


    simple_acc = sum(simple_results) / len(simple_results)
    moderate_acc = sum(moderate_results) / len(moderate_results)
    challenging_acc = sum(challenging_results) / len(
        challenging_results
    )
    all_acc = sum(results) / num_queries
    
    # correct queries calculation
    avg_correct_similarity = np.mean(correct_similarities)
    simple_correct_sim = np.mean(simple_correct_sims)
    moderate_correct_sim = np.mean(moderate_correct_sims)
    challenging_correct_sim = np.mean(challenging_correct_sims)
    
    # incorrect queries calculation
    avg_incorrect_similarity = np.mean(incorrect_similarities)
    simple_incorrect_sim = np.mean(simple_incorrect_sims)
    moderate_incorrect_sim = np.mean(moderate_incorrect_sims)
    challenging_incorrect_sim = np.mean(challenging_incorrect_sims)
    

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
        avg_correct_similarity,
        simple_correct_sim,
        moderate_correct_sim,
        challenging_correct_sim,
        avg_incorrect_similarity,
        simple_incorrect_sim,
        moderate_incorrect_sim,
        challenging_incorrect_sim,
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
        avg_correct_similarity,
        simple_correct_sim,
        moderate_correct_sim,
        challenging_correct_sim,
        avg_incorrect_similarity,
        simple_incorrect_sim,
        moderate_incorrect_sim,
        challenging_incorrect_sim,
        count_lists
    ) = compute_acc_by_diff(exec_result, args.diff_json_path, result_log_file=args.output_log_path)
    
    score_lists = [simple_acc, moderate_acc, challenging_acc, acc] 
    print_data(score_lists, count_lists, metric="EX",result_log_file=args.output_log_path)
    
    sim_cscore_lists = [simple_correct_sim, moderate_correct_sim, challenging_correct_sim, avg_correct_similarity]
    print_data(sim_cscore_lists, count_lists, metric="Correct SQL Length Differences", result_log_file=args.output_log_path)
    
    sim_iscore_lists = [simple_incorrect_sim, moderate_incorrect_sim, challenging_incorrect_sim, avg_incorrect_similarity]
    print_data(sim_iscore_lists, count_lists, metric="Incorrect SQL Length Differences", result_log_file=args.output_log_path)
    
    print(
        "==========================================================================================="
    )
    print(f"Finished EX and soft-metric evaluation for {args.sql_dialect} on Mini Dev set")
    print("\n\n")
