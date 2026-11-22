"""Prompt template, compact tool formatting, and output parsing."""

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
