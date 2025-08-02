import json
import pymysql
import sqlite3
import psycopg2
from sentence_transformers import SentenceTransformer
import torch
import random
import sys

sys.path.append('/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/llm/src')
from prompt_train import generate_combined_prompts_one

def init_embedding_model(model_path=None):
    if model_path is None:
        model_path = "/datasets/ai/sft/hub/models--s2593817--sft-sql-embedding/snapshots/c89964f560f060f20de7c731dc274b0bc77d785a"
    print(f"Loading model from: {model_path}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    model = SentenceTransformer(
        "/datasets/ai/sft/hub/models--s2593817--sft-sql-embedding/snapshots/c89964f560f060f20de7c731dc274b0bc77d785a",
        device=device
    )
    
    return model

def load_jsonl(file_path):
    data = []
    
    with open(file_path, "r") as file:
        for line in file:
            json_obj = json.loads(line)
            data.append(json_obj)  # Store in list
            yield json_obj  # Yield each JSON object one by one

    return data

def load_json(dir):
    with open(dir, "r") as j:
        contents = json.loads(j.read())
    return contents

# psycopg2   2.9.9
def connect_postgresql():
    # Open database connection
    # Connect to the database
    db = psycopg2.connect(
        "dbname=bird user=postgres host=localhost password=li123911 port=5432"
    )
    return db


# PyMySQL  1.1.1
def connect_mysql():
    # Open database connection
    # Connect to the database"
    db = pymysql.connect(
        host="localhost",
        user="root",
        password="li123911",
        database="BIRD",
        # unix_socket="/tmp/mysql.sock",
        unix_socket="/var/run/mysqld/mysqld.sock"
        # port=3306,
    )
    return db

def connect_db(sql_dialect, db_path=None):
    if sql_dialect == "SQLite":
        if db_path:
            conn = sqlite3.connect(f'/work/pi_wenlongzhao_umass_edu/29/users/train_databases/{db_path}/{db_path}.sqlite')
        else:
            conn = sqlite3.connect("/work/pi_wenlongzhao_umass_edu/29/users/BIRD_mysqlite3.db")
        
    elif sql_dialect == "MySQL":
        conn = connect_mysql()
    elif sql_dialect == "PostgreSQL":
        conn = connect_postgresql()
    else:
        raise ValueError("Unsupported SQL dialect")
    return conn

def execute_sql(predicted_sql, ground_truth, num_candidates, db_path, sql_dialect, calculate_func, q_id):
    '''
    :param n: the number of candidate we are considering
    '''
    conn = connect_db(sql_dialect)
    
    # do ground truth first
    try:
        cursor = conn.cursor()
        cursor.execute(ground_truth)
        ground_truth_res = cursor.fetchall()
    except sqlite3.Error as err:
        print(f"Ground Truth SQLite Error: {err}")
        
    # if single string
    if isinstance(predicted_sql, str):
        try:
            cursor.execute(predicted_sql)
            predicted_res = cursor.fetchall()
        except sqlite3.Error as err:
            print(f"q_id: {q_id} \n SQLite Error: {err}\n SQL: {predicted_sql}\n")
            
        # print(f"{predicted_res=}")
        res = calculate_func(predicted_res, ground_truth_res, False)
        
    # if not a string (list of sqls)
    else:
        predicted_lst = [None]*len(predicted_sql)
        for i, sql in enumerate(predicted_sql):
            try:
                cursor.execute(sql)
                predicted_res = cursor.fetchall()
                # append to list
                predicted_lst[i] = predicted_res
            except sqlite3.Error as err:
                print(f"q_id: {q_id} \n SQLite Error: {err}\n SQL: {sql}\n")
            
        res = calculate_func(predicted_lst, ground_truth_res, True, num_candidates)

    conn.close()
    return res

def execute_cg_sql(model, predicted, ground_truth, num_candidates, db_path, sql_dialect, calculate_func, q_id):
    # predicted = [sql1, sql2, sql3]
    conn = connect_db(sql_dialect)
    # do ground truth first
    try:
        cursor = conn.cursor()
        cursor.execute(ground_truth)
        ground_truth_res = cursor.fetchall()
    except sqlite3.Error as err:
        print(f"Ground Truth SQLite Error: {err}")
    
    # retrieve predicted results
    # NOTE: timeout happens in this for loop sequence
    predicted_res = [None]*len(predicted)
    for i, sql in enumerate(predicted):
        try:
            cursor.execute(sql)
            q_res = cursor.fetchall()
            # append to list
            predicted_res[i] = q_res
        except sqlite3.Error as err:
            print(f"q_id: {q_id} \n SQLite Error: {err}\n SQL: {sql}\n")
    
    conn.close()
    # returns averages as floats
    avg_ex, correct_avg_sm, incorrect_avg_sm = calculate_func(model, predicted, ground_truth, predicted_res, ground_truth_res, num_candidates)
    
    # print(f"{predicted_res=}\n{ground_truth=}")
    # print(f"averages for question_id: {q_id}: {avg_ex=}, {correct_avg_sm=}, {incorrect_avg_sm=}")
    return avg_ex, correct_avg_sm, incorrect_avg_sm

def execute_sql_len(predicted, ground_truth, num_candidates, db_path, sql_dialect, calculate_func, q_id):
    # predicted = [sql1, sql2, sql3]
    conn = connect_db(sql_dialect)
    # do ground truth first
    try:
        cursor = conn.cursor()
        cursor.execute(ground_truth)
        ground_truth_res = cursor.fetchall()
    except sqlite3.Error as err:
        print(f"Ground Truth SQLite Error: {err}")
    
    # retrieve predicted results
    # NOTE: timeout happens in this for loop sequence
    predicted_res = [None]*len(predicted)
    for i, sql in enumerate(predicted):
        try:
            cursor.execute(sql)
            q_res = cursor.fetchall()
            # append to list
            predicted_res[i] = q_res
        except sqlite3.Error as err:
            print(f"q_id: {q_id} \n SQLite Error: {err}\n SQL: {sql}\n")
    
    conn.close()
    # returns averages as floats
    avg_ex, correct_avg_sql_len, incorrect_avg_sql_len = calculate_func(predicted, ground_truth, predicted_res, ground_truth_res, num_candidates)
    
    # print(f"{predicted_res=}\n{ground_truth=}")
    # print(f"averages for question_id: {q_id}: {avg_ex=}, {correct_avg_sm=}, {incorrect_avg_sm=}")
    return avg_ex, correct_avg_sql_len, incorrect_avg_sql_len

def get_dpo_pair(predicted, ground_truth, db_table_map, db_path, knowledge, question, calculate_func, sql_dialect):
    # generate prompt 
    # NOTE: not sure if this will work properly
    prompt_content = generate_combined_prompts_one(
        schema=db_table_map[db_path],
        question=question,
        sql_dialect=sql_dialect,
        knowledge=knowledge
    )

    print(f'{prompt_content=}\n\n')
    # connect to db
    conn = connect_db(sql_dialect, db_path)

    try:
        cursor = conn.cursor()
        cursor.execute(ground_truth)
        ground_truth_res = cursor.fetchall()
        ground_truth_res = sorted(ground_truth_res, key=lambda x: json.dumps(x, sort_keys=True))
    except sqlite3.Error as err:
        print(f"Ground Truth SQLite Error: {err}")
    
    print('finished executing ground truth query')
    # Bucket candidates by execution accuracy
    good_bucket = []
    bad_bucket = []
    predicted_res = [None]*len(predicted)
    for i, sql in enumerate(predicted):
        try:
            print(f'{sql=}\n')
            cursor.execute(sql)
            q_res = cursor.fetchall()
            q_res = sorted(q_res, key=lambda x: json.dumps(x, sort_keys=True))
            accuracy = q_res == ground_truth_res
            predicted_res[i] = q_res
            if accuracy == 1:
                good_bucket.append((i, sql))
            else:
                bad_bucket.append((i, sql))
        except sqlite3.Error as err:
            print(f"SQLite Error: {err}\n SQL: {sql}\n")
    conn.close()
    print('finished executing predicted query')
    # Select good example (highest VES score)
    good_sql = None
    best_ves = -1
    print('selecting chosen candidate')
    if good_bucket:
        for idx, sql in good_bucket:
            ves_score = calculate_func(sql, ground_truth, sql_dialect, db_path, iterate_num=15)
            if ves_score > best_ves:
                best_ves = ves_score
                good_sql = predicted[idx]  # Use original formatting
    else:
        # If no good examples, use gold SQL
        good_sql = ground_truth
    print('finished selecting chosen candidate')
    # Select bad example randomly
    bad_sql = None
    if bad_bucket:
        random_idx, _ = random.choice(bad_bucket)
        bad_sql = predicted[random_idx]  # Use original formatting
    else:
        # If no bad examples, select any example different from good_sql
        for i, sql in enumerate(predicted):
            if sql != good_sql:
                bad_sql = sql
                break
    if bad_sql is None:
        return None
    
    print(f'{prompt_content=}\n {good_sql=} \n {bad_sql=}', flush=True)
    return prompt_content, good_sql, bad_sql


def package_sqls(
    sql_path, mode="pred"
):
    
    clean_sqls = []
    db_path_list = []
    q_id_list = []
    if mode == "pred":
        # use chain of thought
        sql_data = json.load(
            open(
                sql_path,
                "r",
            )
        )
        for _, sql_query in sql_data.items():
            if isinstance(raw_sql:=sql_query, str):
                try:
                    parsed_sql, db_name = raw_sql.split("\t----- bird -----\t")
                except ValueError:
                    parsed_sql = raw_sql.strip()
            elif isinstance(sql_query, list):
                parsed_sql = []
                db_name = None
                for raw_sql in sql_query:
                    if isinstance(raw_sql, str):
                        try:
                            if "assistant" in raw_sql:
                                raw_sql = raw_sql.split("assistant")[-1]
                            cleaned_sql = raw_sql.split("\t----- bird -----\t")[0]
                        except ValueError:
                            cleaned_sql = raw_sql.strip()
                    else:
                        cleaned_sql = " "  
                    parsed_sql.append(cleaned_sql) # adding to list
            else:
                parsed_sql = " "
                db_name = "financial"               
            clean_sqls.append(parsed_sql)
    elif mode == "gt":
        # Open and load the ground truth JSON file
        with open(sql_path, "r") as sqls:
            sql_data = json.load(sqls)  # Load the JSON data into a Python object

        # Loop through each item in the ground truth JSON data
        for idx, entry in enumerate(sql_data):
            

            # Extract SQL query and db_id from the current entry
            sql = entry.get("SQL", "").strip()  # Get SQL query
            q_id = entry.get("question_id")
            db_name = entry.get("db_id", "financial")  # Get db_id (default to "financial" if not present)

            # Append the cleaned SQL and database name to the respective lists
            clean_sqls.append(sql)
            db_path_list.append(db_name)
            q_id_list.append(q_id)
    elif mode == "dpo":
        knowledge_list = []
        question_list = []
        # Open and load the ground truth JSON file
        with open(sql_path, "r") as sqls:
            sql_data = json.load(sqls)  # Load the JSON data into a Python object

        # Loop through each item in the ground truth JSON data
        for idx, entry in enumerate(sql_data):
            # Extract SQL query and db_id from the current entry
            sql = entry.get("SQL", "").strip()  # Get SQL query
            db_name = entry.get("db_id", "financial")  # Get db_id (default to "financial" if not present)
            knowledge = entry.get("evidence")
            question = entry.get("question")

            # Append the cleaned SQL and database name to the respective lists
            clean_sqls.append(sql)
            db_path_list.append(db_name)
            knowledge_list.append(knowledge)
            question_list.append(question)
            
        return clean_sqls, db_path_list, question_list, knowledge_list


    return clean_sqls, db_path_list, q_id_list


def sort_results(list_of_dicts):
    return sorted(list_of_dicts, key=lambda x: x["sql_idx"])


def print_data(score_lists, count_lists, metric="F1 Score",result_log_file=None):
    levels = ["simple", "moderate", "challenging", "total"]
    # print("{:20} {:20} {:20} {:20} {:20}".format("", *levels))
    # print("{:20} {:<20} {:<20} {:<20} {:<20}".format("count", *count_lists))

    # print(
    #     f"======================================    {metric}    ====================================="
    # )
    # print("{:20} {:<20.2f} {:<20.2f} {:<20.2f} {:<20.2f}".format(metric, *score_lists))
    
     # Log to file in append mode
    if result_log_file is not None:
        with open(result_log_file, "a") as log_file:
            log_file.write(f"start calculate {metric}\n")
            log_file.write("{:20} {:20} {:20} {:20} {:20}\n".format("", *levels))
            log_file.write(
                "{:20} {:<20} {:<20} {:<20} {:<20}\n".format("count", *count_lists)
            )
            log_file.write(
                f"======================================    {metric}   =====================================\n"
            )
            log_file.write(
                "{:20} {:<20.2f} {:<20.2f} {:<20.2f} {:<20.2f}\n".format(
                    metric, *score_lists
                )
            )
            log_file.write(
                "===========================================================================================\n"
            )
            log_file.write(f"Finished {metric} evaluation for mini dev set\n")
            log_file.write("\n")
