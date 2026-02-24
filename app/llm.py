from .llm_provider import ProviderResponse, get_provider

SYSTEM_INSTRUCTIONS = (
    "You are a senior research engineer. Answer only from the provided context. "
    "If context is insufficient, explicitly state insufficient evidence. "
    "Cite sources inline as [source: filename]."
)


def build_prompt(context: str, query: str) -> str:
    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        "Return sections:\n"
        "1) High-level summary\n"
        "2) Key techniques\n"
        "3) Tradeoffs\n"
        "4) Practical recommendation\n"
        "5) Sources\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n"
    )


def generate_answer(context: str, query: str) -> ProviderResponse:
    prompt = build_prompt(context, query)
    provider = get_provider()
    return provider.generate(prompt)
