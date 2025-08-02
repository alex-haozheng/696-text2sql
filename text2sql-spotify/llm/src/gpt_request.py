import argparse
import json
import os
from tqdm import tqdm
import time
from concurrent.futures import ThreadPoolExecutor
import concurrent.futures
from prompt import generate_combined_prompts_one
import torch
import transformers
from peft import PeftModel

def init_local_model(model_path=None, adapter_path=None):
    if model_path is None:
        model_path = "/datasets/ai/llama3/hub/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95"
        # model_path = "/datasets/ai/llama3/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6"
    print(f"Loading model from: {model_path}")
    
    if adapter_path is None:
        print("No adapter path provided, using default.")
        adapter_path = "/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/dpo_fine_tuning/beta_2e-1/lr_1e-4/final_model"
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model and tokenizer
    base_model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    
    model = PeftModel.from_pretrained(base_model, adapter_path)
    model = model.merge_and_unload()
    
    return model, tokenizer

#NOTE: Change this
def connect_llama(prompt, max_tokens, temperature, stop=None, client=None):
    MAX_RETRY = 5
    
    # Unpack client if provided (should be a tuple of model and tokenizer)
    model, tokenizer = (None, None)
    if client and isinstance(client, tuple) and len(client) == 2:
        model, tokenizer = client

    # Load model and tokenizer if not provided
    if model is None or tokenizer is None:
        try:
            model, tokenizer = init_local_model()
        except Exception as e:
            return f"Failed to load model: {str(e)}"
    
    for attempt in range(MAX_RETRY):
        try:
            #format message for chat_template
            messages = [{"role": "user", "content": prompt}]
            chat_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False
            )
            
            #tokenize input into weird numbers
            inputs = tokenizer(chat_prompt, return_tensors="pt").to("cuda")
            input_ids = inputs.input_ids
            attention_mask = inputs.attention_mask
            
            # Move to GPU if available
            if torch.cuda.is_available():
                input_ids = input_ids.to("cuda")
                model = model.to("cuda")
                        
            # NOTE: Generation (refrain from using pipeline)
            outputs = model.generate(
                input_ids,
                # num_return_sequences=7,
                attention_mask=attention_mask,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                # top_k=10,
                top_p=0.9,
            )
            
            # becomes a ModelOutput Object if we allow output_score (optional)
            # generated_seq = outputs.sequences
            # scores = outputs.scores
            
            #decode the whole list
            responses = []
            for i in range(outputs.shape[0]):
                #extract only model's response
                r = tokenizer.decode(outputs[i], skip_special_tokens=True)
                if "assistant\n\n" in r:
                    r = r.split("assistant\n\n")[-1].strip()
                else:
                    r = r.replace(chat_prompt, "").strip()
                responses.append(r)
            
            return responses
        
        except Exception as e:
            print(f"Attempt {attempt+1}/{MAX_RETRY} failed: {e}")
            time.sleep(1)  # Wait before retrying
    
    # for candidate generation
    return "" 
    return "Error: Failed to generate response after multiple attempts."

def new_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)

def decouple_question_schema(datasets):
    question_list = []
    db_path_list = []
    
    knowledge_list = []
    for i, data in enumerate(datasets):
        question_list.append(data["question"])
        cur_db_path = data["db_id"]
        db_path_list.append(cur_db_path)
        knowledge_list.append(data["evidence"])

    return question_list, db_path_list, knowledge_list


def generate_sql_file(output_lst, output_path=None):
    """
    Function to save the SQL results to a file.
    output_list is a grouped questions list of tuples ([sql_list], i)
    """
    result = {}
    output_lst.sort(key=lambda x: x[1])
    for question_group in output_lst:        
        question_index = question_group[1]
        result[question_index] = question_group[0]

    if output_path:
        directory_path = os.path.dirname(output_path)
        new_directory(directory_path)
        json.dump(result, open(output_path, "w"), indent=4)

    return result


def init_client(adapter_path=None):
    # Load the local model and tokenizer
    model, tokenizer = init_local_model(adapter_path=adapter_path)
    
    # Return as a tuple that will be used as the "client"
    return (model, tokenizer)


def post_process_response(response, db_path):
    sql_lst = []
    db_id = db_path.split("/")[-1].split(".sqlite")[0]
    for r in response:
        sql = r
        sql = f"{sql}\t----- bird -----\t{db_id}"
        sql_lst.append(sql)
    return sql_lst


def worker_function(question_data):
    prompt, client, db_path, question, i = question_data
    response = connect_llama(prompt, 512, 0.1, ["--", "\n\n", ";", "#"], client)
    # NOTE: Changed so that sql represents a list of sqls
    sql_lst = post_process_response(response, db_path)
    print(f"Processed {i}th question: {question}")
    return sql_lst, i



def collect_response_from_llama(
    db_path_list,   
    question_list,
    sql_dialect,
    num_threads=4,
    knowledge_list=None,
    adapter_path=None
):
    client = init_client(adapter_path=adapter_path)

    tasks = [
        (
            generate_combined_prompts_one(
                db_path=db_path_list[i],
                question=question_list[i],
                sql_dialect=sql_dialect,
                knowledge=knowledge_list[i],
            ),
            client,
            db_path_list[i],
            question_list[i],
            i,
        )
        for i in range(len(question_list))
    ]
    responses = []
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_task = {
            executor.submit(worker_function, task): task for task in tasks
        }
        for future in tqdm(
            concurrent.futures.as_completed(future_to_task), total=len(tasks)
        ):
            responses.append(future.result())
    return responses


if __name__ == "__main__":
    args_parser = argparse.ArgumentParser()
    args_parser.add_argument("--eval_path", type=str, default="")
    args_parser.add_argument("--mode", type=str, default="dev")
    args_parser.add_argument("--use_knowledge", type=str, default="False")
    args_parser.add_argument("--data_output_path", type=str)
    args_parser.add_argument("--adapter_path", type=str)
    args_parser.add_argument("--chain_of_thought", type=str)
    args_parser.add_argument("--num_processes", type=int, default=1)
    args_parser.add_argument("--sql_dialect", type=str, default="SQLite")
    args = args_parser.parse_args()

    eval_data = json.load(open(args.eval_path, "r"))
    

    question_list, db_path_list, knowledge_list = decouple_question_schema(
        datasets=eval_data 
    )


    assert len(question_list) == len(knowledge_list)

    if args.use_knowledge == "True":
        responses = collect_response_from_llama(
            db_path_list,
            question_list,
            args.sql_dialect,
            args.num_processes,
            knowledge_list,
            args.adapter_path
        )
    else:
        responses = collect_response_from_llama(
            question_list,
            args.sql_dialect,
            args.num_processes,
            args.adapter_path
        )
        

    if args.chain_of_thought == "True":
        output_name = (
            args.data_output_path
            + "llama3b_dpo_"
            + args.mode
            + "_"
            + args.sql_dialect
            + ".json"
        )
    else:
        output_name = (
            args.data_output_path
            + "alex_"
            + args.mode
            + "_"
            + "_"
            + args.sql_dialect
            + ".json"
        )
        
    generate_sql_file(output_lst=responses, output_path=output_name)

    print(
        "successfully collect results from  for {} evaluation; SQL dialect {} Use knowledge: {}; Use COT: {}".format(
            args.mode,
            args.sql_dialect,
            args.use_knowledge,
            args.chain_of_thought,
        )
    )
