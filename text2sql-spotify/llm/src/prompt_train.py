def generate_schema_prompt(schema):
    db_id = schema["db_id"]
    table_names = schema["table_names_original"]
    column_names = schema["column_names_original"]
    column_types = schema["column_types"]
    primary_keys = schema["primary_keys"]

    # Build mapping from column index to (table_id, col_name)
    column_index_map = {i: (table_id, col_name) for i, (table_id, col_name) in enumerate(column_names)}

    # Build columns grouped by table
    table_columns = {i: [] for i in range(len(table_names))}
    for col_idx, (table_id, col_name) in enumerate(column_names):
        if table_id == -1 or col_name.strip() == "*" or not col_name.strip():
            continue

        col_type = column_types[col_idx]
        pk_str = " PRIMARY KEY" if col_idx in primary_keys else ""
        table_columns[table_id].append(f"{col_name} {col_type.upper()}{pk_str}")

    # Construct CREATE TABLE statements
    ddl_lines = []
    for table_id, table_name in enumerate(table_names):
        cols = table_columns[table_id]
        if not cols:
            continue
        col_definitions = ",\n    ".join(cols)
        ddl_lines.append(f"CREATE TABLE {table_name} (\n    {col_definitions}\n);")

    return "\n\n".join(ddl_lines)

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

def generate_schema_prompt_postgresql(schema):
    db_id = schema["db_id"]
    table_names = schema["table_names_original"]
    column_names = schema["column_names_original"]
    column_types = schema["column_types"]
    primary_keys = schema["primary_keys"]

    # Build mapping from column index to (table_id, col_name)
    column_index_map = {i: (table_id, col_name) for i, (table_id, col_name) in enumerate(column_names)}

    # Build columns grouped by table
    table_columns = {i: [] for i in range(len(table_names))}
    for col_idx, (table_id, col_name) in enumerate(column_names):
        if table_id == -1 or col_name.strip() == "*" or not col_name.strip():
            continue

        col_type = column_types[col_idx]
        pk_str = " PRIMARY KEY" if col_idx in primary_keys else ""
        table_columns[table_id].append(f"{col_name} {col_type.upper()}{pk_str}")

    # Construct CREATE TABLE statements
    ddl_lines = []
    for table_id, table_name in enumerate(table_names):
        cols = table_columns[table_id]
        if not cols:
            continue
        col_definitions = ",\n    ".join(cols)
        ddl_lines.append(f"CREATE TABLE {table_name} (\n    {col_definitions}\n);")

    return "\n\n".join(ddl_lines)

def generate_combined_prompts_one(schema, question, sql_dialect, knowledge=None, cotRequired=False):
    schema_prompt = generate_schema_prompt(schema)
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

    
    