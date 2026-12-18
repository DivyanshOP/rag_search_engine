import json
import re
import sys
import time
from collections.abc import Callable

from openai import APIConnectionError, InternalServerError, RateLimitError
from sentence_transformers import CrossEncoder

from lib.llm import ask_llm

# Fetch more candidates than requested, so that re-ranking can promote lower results
RERANK_LIMIT_MULTIPLIER = 5
SECONDS_BETWEEN_CALLS = 3
MAX_ATTEMPTS = 3
MAX_DESCRIPTION_CHARS = 2000
# Shorter, because a batch prompt holds every candidate
MAX_BATCH_DESCRIPTION_CHARS = 1000
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-TinyBERT-L2-v2"

INDIVIDUAL_PROMPT = """Rate how well this movie matches the search query.

Query: "{query}"
Movie: {title} - {description}

Consider:
- Direct relevance to query
- User intent (what they're looking for)
- Content appropriateness

Rate 0-10 (10 = perfect match).
Output ONLY the number in your response, no other text or explanation.

Score:"""

BATCH_PROMPT = """Rank the movies listed below by relevance to the following search query.

Query: "{query}"

Movies:
{movies}

Return the movie IDs in order of relevance, best match first.

Your response must be a raw JSON array of integers.
Do not wrap the JSON in Markdown. Do not use a ```json code block.
Do not include any explanatory text.

For example:
[75, 12, 34, 2, 1]

Ranking:"""


def ask_until_valid[T](prompt: str, parse: Callable[[str], T | None]) -> T | None:
    """Ask the LLM until parse accepts the answer. Return None if it never does."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        if attempt > 1:
            time.sleep(SECONDS_BETWEEN_CALLS)
        try:
            parsed = parse(ask_llm(prompt))
        except (APIConnectionError, InternalServerError, RateLimitError):
            if attempt == MAX_ATTEMPTS:
                raise
            continue
        if parsed is not None:
            return parsed
    return None


def parse_score(answer: str) -> float | None:
    """Read answers like "8", "8.5", "8/10" or "Score: 8". Return None for anything else."""
    match = re.fullmatch(r"(?:score:)?\s*(\d+(?:\.\d+)?)\s*(?:/\s*10)?\.?", answer.strip(" *\n"), re.IGNORECASE)
    if not match:
        return None
    score = float(match.group(1))
    return score if score <= 10 else None


def score_document(query: str, document: dict) -> float:
    prompt = INDIVIDUAL_PROMPT.format(
        query=query,
        title=document["title"],
        description=document["description"][:MAX_DESCRIPTION_CHARS],
    )
    score = ask_until_valid(prompt, parse_score)
    if score is None:
        print(f"Warning: no valid score for '{document['title']}', using 0", file=sys.stderr)
        return 0.0
    return score


def rerank_individual(query: str, results: list[dict], limit: int) -> list[dict]:
    reranked = []
    for i, result in enumerate(results):
        if i > 0:
            time.sleep(SECONDS_BETWEEN_CALLS)
        reranked.append({**result, "rerank_score": score_document(query, result["document"])})
    # The sort is stable, so equal scores stay in RRF order
    reranked.sort(key=lambda result: result["rerank_score"], reverse=True)
    return reranked[:limit]


def parse_json_list(answer: str) -> list | None:
    """Read a JSON list from an LLM answer. Return None for anything else."""
    # Models sometimes add a Markdown code block even when told not to
    answer = re.sub(r"^```(?:json)?\s*|\s*```$", "", answer.strip())
    try:
        parsed = json.loads(answer)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, list) else None


def parse_ranking(answer: str, valid_ids: set[int]) -> list[int] | None:
    """Read a JSON list of movie IDs, dropping unknown and repeated ones. Return None if none are left."""
    ranking = parse_json_list(answer)
    if ranking is None:
        return None
    known_ids = [doc_id for doc_id in ranking if type(doc_id) is int and doc_id in valid_ids]
    return list(dict.fromkeys(known_ids)) or None


def rerank_batch(query: str, results: list[dict], limit: int) -> list[dict]:
    if not results:
        return []

    movies = "\n".join(
        f"ID {result['id']}: {result['document']['title']} - "
        f"{' '.join(result['document']['description'].split())[:MAX_BATCH_DESCRIPTION_CHARS]}"
        for result in results
    )
    valid_ids = {result["id"] for result in results}
    ranking = ask_until_valid(
        BATCH_PROMPT.format(query=query, movies=movies),
        lambda answer: parse_ranking(answer, valid_ids),
    )
    if ranking is None:
        print("Warning: no valid ranking from the LLM, keeping the RRF order", file=sys.stderr)
        ranking = []

    # Movies the LLM left out go last, in RRF order
    positions = {doc_id: position for position, doc_id in enumerate(ranking)}
    ordered = sorted(results, key=lambda result: positions.get(result["id"], len(ranking)))
    return [{**result, "rerank_rank": rank} for rank, result in enumerate(ordered[:limit], 1)]


def rerank_cross_encoder(query: str, results: list[dict], limit: int) -> list[dict]:
    if not results:
        return []

    pairs = [
        [query, f"{result['document']['title']} - {result['document']['description']}"]
        for result in results
    ]
    cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
    scores = cross_encoder.predict(pairs)

    reranked = [
        {**result, "cross_encoder_score": float(score)}
        for result, score in zip(results, scores)
    ]
    reranked.sort(key=lambda result: result["cross_encoder_score"], reverse=True)
    return reranked[:limit]


RERANKERS = {
    "individual": rerank_individual,
    "batch": rerank_batch,
    "cross_encoder": rerank_cross_encoder,
}
