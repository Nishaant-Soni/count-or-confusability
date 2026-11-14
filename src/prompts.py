"""Prompt template, compact tool formatting, and output parsing."""

import json

SYSTEM = "You choose the single best tool for a user request. Answer with JSON only."


def format_tools(names, descriptions):
    """Compact tool block: one `name: description` line per tool (cost rule 1)."""
    return "\n".join(f"{n}: {descriptions[n]}" for n in names)


def build_messages(tool_block, query):
    user = (
        f"Available tools:\n{tool_block}\n\n"
        f"User request: {query}\n\n"
        'Reply with {"tool": "<name>"}, using one tool name exactly as written above.'
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def first_json_object(text):
    """The first JSON object in the text (code fences and surrounding prose are skipped)."""
    decoder = json.JSONDecoder()
    for i, ch in enumerate(text or ""):
        if ch == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def normalize(name):
    return name.strip().strip("\"'`").strip().lower()


def parse_output(text, candidates, gold):
    """Score one model output. Returns (pred, outcome).

    outcome is `correct` (matches the gold tool), `wrong` (matches another listed tool),
    `hallucinated` (matches no listed tool), or `invalid` (no JSON object with a string
    "tool" field). A matched pred is returned with the listed tool's exact spelling.
    """
    obj = first_json_object(text)
    if obj is None or not isinstance(obj.get("tool"), str):
        return None, "invalid"
    pred = obj["tool"]
    listed = {normalize(c): c for c in candidates}
    key = normalize(pred)
    if key not in listed:
        return pred, "hallucinated"
    return listed[key], "correct" if listed[key] == gold else "wrong"
