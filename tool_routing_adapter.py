"""Dataset adapter for the `routing` config of stanley-nv/tool-routing-data."""
from hashlib import sha256

from d1ft.adapters import register_adapter

# Keep the descriptions, order, and instruction identical for all splits/runs.
CRITERIA = {
    "wiki": "Look up established encyclopedic facts, people, places, history, or concepts.",
    "websearch": "Search the web for information, recommendations, how-to guides, or online resources.",
    "weather": "Get current weather conditions or weather forecasts.",
    "news": "Find recent news, headlines, or current events.",
    "files": "Read, create, edit, list, or organize files and folders.",
    "shell": "Run a terminal command, shell operation, or system command.",
    "other": "Respond directly when none of the listed tools is appropriate.",
}
LABELS = list(CRITERIA)
INSTRUCTIONS = "Which tool should handle the user's request? Choose exactly one best tool."


@register_adapter("tool_routing")
def tool_routing(rec: dict) -> dict:
    query, label = rec["query"], rec["label"]
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"Invalid query: {query!r}")
    if not isinstance(label, str) or label not in CRITERIA:
        raise ValueError(f"Unknown routing label: {label!r}")
    return {
        "id": sha256(query.encode("utf-8")).hexdigest(),
        "state": query,
        "questions": {"route": {
            "type": "choice",
            "instructions": INSTRUCTIONS,
            "options": LABELS.copy(),
            "criteria": CRITERIA.copy(),
        }},
        "gold": {"route": label},
    }

