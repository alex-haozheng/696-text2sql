import time
import torch
import transformers

def init_local_model(model_path=None):
    if model_path is None:
        model_path = "/datasets/ai/llama3/hub/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95"
    print(f"Loading model from: {model_path}")
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model and tokenizer
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    
    return model, tokenizer

#NOTE: Change this
def connect_llama(prompt, max_tokens, temperature, stop=None, client=None):
    MAX_RETRY = 2
    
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
                num_return_sequences=5,
                attention_mask=attention_mask,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                top_k=10,
                top_p=0.8,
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
            
    return "Error: Failed to generate response after multiple attempts."

prompt="""CREATE TABLE customers
(
`CustomerID` INT not null primary key,
`Segment` TEXT null ,
`Currency` TEXT null 
);

CREATE TABLE gasstations
(
`GasStationID` INT not null primary key,
`ChainID` INT null ,
`Country` TEXT null ,
`Segment` TEXT null 
);

CREATE TABLE products
(
`ProductID` INT not null primary key,
`Description` TEXT null 
);

CREATE TABLE transactions_1k
(
`TransactionID` INT not null primary key,
`Date` DATE null ,
`Time` TEXT null ,
`CustomerID` INT null ,
`CardID` INT null ,
`GasStationID` INT null ,
`ProductID` INT null ,
`Amount` INT null ,
`Price` DOUBLE null 
);

CREATE TABLE yearmonth
(
`CustomerID` INT not null primary key,
`Date` VARCHAR(255) not null ,
`Consumption` DOUBLE null 
);

-- Using valid MySQL and understanding External Knowledge, answer the following questions for the tables provided above.
-- What is the ratio of customers who pay in EUR against customers who pay in CZK?
-- External Knowledge: ratio of customers who pay in EUR against customers who pay in CZK = count(Currency = 'EUR') / count(Currency = 'CZK').


Generate the MySQL for the above question after thinking step by step: 

In your response, you do NOT need to mention your intermediate steps. 
Do not include any comments in your response.
Do NOT need to start with the symbol ```
You only need to return the result MySQL SQL code
start from SELECT
"""

res = connect_llama(prompt, 512, 1.0, ["--", "\n\n", ";", "#"], None)
for r in res:
    print(f"{r=}")