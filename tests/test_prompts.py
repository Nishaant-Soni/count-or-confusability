import pytest

from src.prompts import build_messages, format_tools, parse_output

CANDIDATES = ["Discount", "SEOTool", "PDF&URLTool"]


@pytest.mark.parametrize("text, pred, outcome", [
    ('{"tool": "Discount"}', "Discount", "correct"),
    ('{"tool": "SEOTool"}', "SEOTool", "wrong"),
    ('{"tool": "  `discount` "}', "Discount", "correct"),
    ('{"tool": "\\"SEOTOOL\\""}', "SEOTool", "wrong"),
    ('```json\n{"tool": "PDF&URLTool"}\n```', "PDF&URLTool", "wrong"),
    ('Sure! {"tool": "Discount"} is best.', "Discount", "correct"),
    ('{"tool": "CouponFinder"}', "CouponFinder", "hallucinated"),
    ('{"name": "Discount"}', None, "invalid"),
    ('{"tool": 3}', None, "invalid"),
    ("Discount", None, "invalid"),
    ("", None, "invalid"),
    (None, None, "invalid"),
    ('{broken {"tool": "Discount"}', "Discount", "correct"),
])
def test_parse_output(text, pred, outcome):
    assert parse_output(text, CANDIDATES, "Discount") == (pred, outcome)


def test_tool_from_catalog_but_not_listed_is_hallucinated():
    assert parse_output('{"tool": "HouseRentingTool"}', CANDIDATES, "Discount")[1] == "hallucinated"


def test_prompt_template():
    msgs = build_messages(format_tools(["a", "b"], {"a": "does A", "b": "does B"}), "do A")
    assert msgs[0] == {"role": "system", "content": "You choose the single best tool for a user request. Answer with JSON only."}
    assert msgs[1]["content"] == (
        "Available tools:\na: does A\nb: does B\n\nUser request: do A\n\n"
        'Reply with {"tool": "<name>"}, using one tool name exactly as written above.'
    )
