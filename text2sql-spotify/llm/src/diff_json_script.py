import json

# Input and output file paths
input_file = "/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/llm/exp_result/minidev_sqlite.json"  # Replace with your actual input file path
output_file = "/work/pi_wenlongzhao_umass_edu/29/users/azheng/text2sql-spotify/llm/exp_result/minidev_diff_sqlite.jsonl"  # Replace with your desired output file path

# Load the entire JSON file
with open(input_file, "r") as infile:
    data = json.load(infile)  # Load as a full JSON object

# Ensure data is a list of dictionaries
if isinstance(data, dict):  # If the JSON root is a single dictionary
    data = [data]  # Convert to a list for uniform processing

# Process and write to JSONL
with open(output_file, "w") as outfile:
    for entry in data:
        if "difficulty" in entry:
            json.dump({"difficulty": entry["difficulty"]}, outfile)
            outfile.write("\n")  # Ensure newline for JSONL format

print(f"Filtered JSONL file '{output_file}' created successfully!")
