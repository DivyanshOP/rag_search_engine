from lib.reranking import MAX_BATCH_DESCRIPTION_CHARS, ask_until_valid, parse_json_list

EVALUATION_PROMPT = """Rate how relevant each result is to this query on a 0-3 scale:

Query: "{query}"

Results:
{results}

Scale:
- 3: Highly relevant
- 2: Relevant
- 1: Marginally relevant
- 0: Not relevant

Do NOT give any numbers other than 0, 1, 2, or 3.

Return ONLY the scores in the same order you were given the documents. Return a valid JSON list, nothing else. For example:

[2, 0, 3, 2, 0, 1]"""


def parse_scores(answer: str, count: int) -> list[int] | None:
    """Read a JSON list of exactly count scores from 0 to 3. Return None for anything else."""
    scores = parse_json_list(answer)
    # A list of the wrong length can't be matched up with the results
    if scores is None or len(scores) != count:
        return None
    if not all(type(score) is int and 0 <= score <= 3 for score in scores):
        return None
    return scores


def evaluate_results(query: str, results: list[dict]) -> list[int] | None:
    """Have the LLM score each result from 0 to 3. Return None if it never gives valid scores."""
    if not results:
        return []

    formatted_results = "\n".join(
        f"{i}. {result['document']['title']} - "
        f"{' '.join(result['document']['description'].split())[:MAX_BATCH_DESCRIPTION_CHARS]}"
        for i, result in enumerate(results, 1)
    )
    return ask_until_valid(
        EVALUATION_PROMPT.format(query=query, results=formatted_results),
        lambda answer: parse_scores(answer, len(results)),
    )
