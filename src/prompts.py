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


PAD_HEADER = "Background notes (not tools):"


def build_padded_messages(tool_block, query, before=(), after=()):
    """build_messages with Wikipedia paragraphs before and after the tool block (length control, H5).

    Each side of padding sits under its own "Background notes (not tools)" header, so it stays
    separate from the tool list. With no paragraphs this is exactly build_messages.
    """
    parts = []
    if before:
        parts.append(PAD_HEADER + "\n" + "\n\n".join(before))
    parts.append(f"Available tools:\n{tool_block}")
    if after:
        parts.append(PAD_HEADER + "\n" + "\n\n".join(after))
    parts.append(f"User request: {query}")
    parts.append('Reply with {"tool": "<name>"}, using one tool name exactly as written above.')
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n\n".join(parts)}]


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
    """Score one model output. Returns (pred, outcome, reply_format).

    outcome is `correct` (matches the gold tool), `wrong` (matches another listed tool),
    `hallucinated` (a JSON "tool" value that matches no listed tool), or `invalid`.
    A matched pred is returned with the listed tool's exact spelling.

    reply_format is `json` (a JSON object with a string "tool" field), `bare` (no JSON
    object, but the whole reply, after the same normalization, is exactly one listed
    tool's name), or `none` (neither, scored invalid). Bare replies are scored like JSON
    ones; strict scoring counts only `json` replies (decided on the dev set, Nov 20).
    """
    listed = {normalize(c): c for c in candidates}
    obj = first_json_object(text)
    if obj is None:
        bare = listed.get(normalize(text or ""))
        if bare is None:
            return None, "invalid", "none"
        return bare, "correct" if bare == gold else "wrong", "bare"
    if not isinstance(obj.get("tool"), str):
        return None, "invalid", "none"
    key = normalize(obj["tool"])
    if key not in listed:
        return obj["tool"], "hallucinated", "json"
    return listed[key], "correct" if listed[key] == gold else "wrong", "json"
