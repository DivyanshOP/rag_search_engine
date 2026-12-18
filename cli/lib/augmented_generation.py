from lib.reranking import MAX_DESCRIPTION_CHARS, ask_until_valid

RAG_PROMPT = """You are a RAG agent for Webflyx, a movie streaming service.
Your task is to provide a natural-language answer to the user's query based on documents retrieved during search.
Provide a comprehensive answer that addresses the user's query.

Query: {query}

Documents:
{docs}

Answer:"""

CITATIONS_PROMPT = """Answer the query below and give information based on the provided documents.

The answer should be tailored to users of Webflyx, a movie streaming service.
If not enough information is available to provide a good answer, say so, but give the best answer possible while citing the sources available.

Query: {query}

Documents:
{documents}

Instructions:
- Provide a comprehensive answer that addresses the query
- Cite sources in the format [1], [2], etc. when referencing information
- If sources disagree, mention the different viewpoints
- If the answer isn't in the provided documents, say "I don't have enough information"
- Be direct and informative

Answer:"""

QUESTION_PROMPT = """Answer the user's question based on the provided movies that are available on Webflyx, a streaming service.

Question: {question}

Documents:
{context}

Instructions:
- Answer questions directly and concisely
- Be casual and conversational
- Don't be cringe or hype-y
- Talk like a normal person would in a chat conversation

Answer:"""


def format_documents(results: list[dict]) -> str:
    return "\n\n".join(
        f"{result['document']['title']} - {result['document']['description'][:MAX_DESCRIPTION_CHARS]}"
        for result in results
    )


def generate_answer(query: str, results: list[dict]) -> str | None:
    """Answer the query from the search results. Return None if the LLM never gives any text."""
    docs = format_documents(results)
    # Free models sometimes return an empty answer, which counts as invalid
    return ask_until_valid(RAG_PROMPT.format(query=query, docs=docs), lambda answer: answer or None)


def generate_cited_answer(query: str, results: list[dict]) -> str | None:
    """Answer the query, citing results by position. Return None if the LLM never gives any text."""
    # Numbered in the order the results are printed, so that [1] is the first one
    documents = "\n\n".join(
        f"[{i}] {result['document']['title']} - {result['document']['description'][:MAX_DESCRIPTION_CHARS]}"
        for i, result in enumerate(results, 1)
    )
    return ask_until_valid(
        CITATIONS_PROMPT.format(query=query, documents=documents),
        lambda answer: answer or None,
    )


def answer_question(question: str, results: list[dict]) -> str | None:
    """Answer the question conversationally. Return None if the LLM never gives any text."""
    return ask_until_valid(
        QUESTION_PROMPT.format(question=question, context=format_documents(results)),
        lambda answer: answer or None,
    )
