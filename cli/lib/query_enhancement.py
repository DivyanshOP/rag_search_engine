from lib.llm import ask_llm

SPELL_PROMPT = """Fix any spelling errors in the user-provided movie search query below.
Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
Preserve punctuation and capitalization unless a change is required for a typo fix.
If there are no spelling errors, or if you're unsure, output the original query unchanged.
Output only the final query text, nothing else.
User query: "{query}"
"""

REWRITE_PROMPT = """Rewrite the user-provided movie search query below to be more specific and searchable.

Consider:
- Common movie knowledge (famous actors, popular films)
- Genre conventions (horror = scary, animation = cartoon)
- Keep the rewritten query concise (under 10 words)
- It should be a Google-style search query, specific enough to yield relevant results
- Don't use boolean logic

Examples:
- "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
- "movie about bear in london with marmalade" -> "Paddington London marmalade"
- "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

If you cannot improve the query, output the original unchanged.
Output only the rewritten query text, nothing else.

User query: "{query}"
"""

EXPAND_PROMPT = """Expand the user-provided movie search query below with related terms.

Add synonyms and related concepts that might appear in movie descriptions.
Keep expansions relevant and focused.
Output only the additional terms; they will be appended to the original query.

Examples:
- "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
- "action movie with bear" -> "action thriller bear chase fight adventure"
- "comedy with bear" -> "comedy funny bear humor lighthearted"

User query: "{query}"
"""

PROMPTS = {
    "spell": SPELL_PROMPT,
    "rewrite": REWRITE_PROMPT,
    "expand": EXPAND_PROMPT,
}


def enhance_query(query: str, method: str) -> str:
    answer = ask_llm(PROMPTS[method].format(query=query))
    # The prompt shows the query in quotes, and models sometimes copy them
    if not query.startswith('"'):
        answer = answer.strip('"')
    # Keep the original query if the model returned nothing
    if not answer:
        return query

    if method == "expand":
        terms = " ".join(answer.split())
        # Models sometimes repeat the whole query before the new terms
        if terms.lower().startswith(query.lower()):
            return terms
        return f"{query} {terms}"
    return answer
