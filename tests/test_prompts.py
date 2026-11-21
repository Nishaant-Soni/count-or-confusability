import pytest

from src.prompts import build_messages, format_tools, parse_output

CANDIDATES = ["Discount", "SEOTool", "PDF&URLTool"]


@pytest.mark.parametrize("text, pred, outcome, fmt", [
    ('{"tool": "Discount"}', "Discount", "correct", "json"),
    ('{"tool": "SEOTool"}', "SEOTool", "wrong", "json"),
    ('{"tool": "  `discount` "}', "Discount", "correct", "json"),
    ('{"tool": "\\"SEOTOOL\\""}', "SEOTool", "wrong", "json"),
    ('```json\n{"tool": "PDF&URLTool"}\n```', "PDF&URLTool", "wrong", "json"),
    ('Sure! {"tool": "Discount"} is best.', "Discount", "correct", "json"),
    ('{"tool": "CouponFinder"}', "CouponFinder", "hallucinated", "json"),
    ('{"name": "Discount"}', None, "invalid", "none"),
    ('{"tool": 3}', None, "invalid", "none"),
    ('{broken {"tool": "Discount"}', "Discount", "correct", "json"),
    # bare replies: no JSON object, but the whole reply is exactly one listed tool
    ("Discount", "Discount", "correct", "bare"),
    ("SEOTool", "SEOTool", "wrong", "bare"),
    ("  `discount`\n", "Discount", "correct", "bare"),
    ('"PDF&URLTool"', "PDF&URLTool", "wrong", "bare"),
    # anything short of an exact name stays invalid: no fuzzy or partial matching
    ("Discount.", None, "invalid", "none"),
    ("I would use Discount", None, "invalid", "none"),
    ("Discount SEOTool", None, "invalid", "none"),
    ("CouponFinder", None, "invalid", "none"),
    ("HouseRentingTool", None, "invalid", "none"),  # a real tool, but not in this list
    ("", None, "invalid", "none"),
    (None, None, "invalid", "none"),
])
def test_parse_output(text, pred, outcome, fmt):
    assert parse_output(text, CANDIDATES, "Discount") == (pred, outcome, fmt)


def test_json_takes_precedence_over_a_bare_reading():
    # a JSON reply is scored from its "tool" field even if it names an unlisted tool
    assert parse_output('{"tool": "CouponFinder"}', CANDIDATES, "Discount")[1:] == ("hallucinated", "json")


def test_tool_from_catalog_but_not_listed_is_hallucinated():
    assert parse_output('{"tool": "HouseRentingTool"}', CANDIDATES, "Discount")[1] == "hallucinated"


def test_prompt_template():
    msgs = build_messages(format_tools(["a", "b"], {"a": "does A", "b": "does B"}), "do A")
    assert msgs[0] == {"role": "system", "content": "You choose the single best tool for a user request. Answer with JSON only."}
    assert msgs[1]["content"] == (
        "Available tools:\na: does A\nb: does B\n\nUser request: do A\n\n"
        'Reply with {"tool": "<name>"}, using one tool name exactly as written above.'
    )
