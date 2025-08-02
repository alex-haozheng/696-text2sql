from sentence_transformers import SentenceTransformer
import torch
import timeit
import time

# if model_path is None:
#     model_path = "/datasets/ai/llama3/hub/models--meta-llama--Llama-3.2-3B-Instruct/snapshots/0cb88a4f764b7a12671c53f0838cd831a0843b95"
    # model_path = "/datasets/ai/llama3/hub/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6"
# print(f"Loading model from: {model_path}")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Download from the 🤗 Hub
model = SentenceTransformer(
    "/datasets/ai/sft/hub/models--s2593817--sft-sql-embedding/snapshots/c89964f560f060f20de7c731dc274b0bc77d785a",
    device=device
)
# Run inference
sentences = [
    'What is the ratio of customers who pay in EUR against customers who pay in CZK?',
    "SELECT CAST(SUM(IIF(Currency = 'EUR', 1, 0)) AS FLOAT) / SUM(IIF(Currency = 'CZK', 1, 0)) AS ratio FROM customers",
    "SELECT T1.CustomerID FROM customers AS T1 INNER JOIN yearmonth AS T2 ON T1.CustomerID = T2.CustomerID WHERE T1.Segment = 'LAM' AND SUBSTR(T2.Date, 1, 4) = '2012' GROUP BY T1.CustomerID ORDER BY SUM(T2.Consumption) ASC LIMIT 1"
]
def fx():
    embeddings = model.encode(sentences)
    
# print("inference takes: ", timeit.timeit(fx, number=100), "seconds")
t0 = time.process_time()
embeddings = model.encode(sentences)
t1 = time.process_time()
print("inference time: ", t1-t0)
print(type(embeddings))
print(embeddings.shape)
# [3, 768]

# Get the similarity scores for the embeddings
similarities = model.similarity(embeddings, embeddings)
print(similarities.shape)
print(similarities)
# [3, 3]
