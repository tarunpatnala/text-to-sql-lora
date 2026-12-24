"""The prompt. Training, evaluation and serving all build it here, so it is always the same."""

import re

INSTRUCTION = (
    "Write one SQLite query that answers the question. "
    "Use only the tables given. Reply with the SQL and nothing else."
)


def build_prompt(tokenizer, schema: str, question: str) -> str:
    messages = [
        {"role": "system", "content": INSTRUCTION},
        {"role": "user", "content": f"{schema}\n\nQuestion: {question}"},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def extract_sql(text: str) -> str:
    """Remove a Markdown code fence if there is one, and the final semicolon."""
    fenced = re.search(r"```(?:sql|sqlite)?\s*(.*?)(?:```|$)", text, re.DOTALL | re.IGNORECASE)
    return (fenced.group(1) if fenced else text).strip().rstrip(";").strip()
