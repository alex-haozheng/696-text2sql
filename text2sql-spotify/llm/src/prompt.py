from table_schema import generate_schema_prompt


def generate_comment_prompt(question, sql_dialect, knowledge=None):
    knowledge_text = f"\n\n## External Knowledge:\n{knowledge}" if knowledge else ""
    
    return (

        f"## Question:\n\"{question}\"\n\n"

        f"{knowledge_text}"

        f"## SQL Query:\n"
        f"(Generate the {sql_dialect} SQL query here. Use best practices such as JOINs, filters, and optimizations.)"

    )

def generate_cot_prompt(sql_dialect):
    return f"\nGenerate the {sql_dialect} for the above question after thinking step by step: "


def generate_instruction_prompt(sql_dialect):
    return f"""
    \nYou are an expert SQL assistant. Given a database schema, external knowledge, and a natural language question, generate an optimized SQL query.

    Remember:
    1. Do not include any comments in your response.
    2. Do not need to start with the symbol ```
    3. You only need to return the result {sql_dialect} SQL code
    4. Start from SELECT
    5. Do not mention your intermediate steps in the response. 

    Give me the final answer (the final SQL query result).
    """


def generate_combined_prompts_one(db_path, question, sql_dialect, knowledge=None, cotRequired=False):
    schema_prompt = generate_schema_prompt(sql_dialect, db_path)
    comment_prompt = generate_comment_prompt(question, sql_dialect, knowledge)
    cot_prompt = generate_cot_prompt(sql_dialect)
    instruction_prompt = generate_instruction_prompt(sql_dialect)

    if cotRequired==True:
        combined_prompts = "\n\n".join(
        [instruction_prompt, schema_prompt, comment_prompt, cot_prompt]
        )
    else:
        combined_prompts = "\n\n".join(
        [instruction_prompt, schema_prompt, comment_prompt]
    )
    
    return combined_prompts
