import os

from dotenv import load_dotenv
from openai import OpenAI

MODEL = "openrouter/free"


def ask_llm(prompt: str) -> str:
    load_dotenv()
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    # Free models sometimes return no choices or no text
    if not response.choices:
        return ""
    return (response.choices[0].message.content or "").strip()
