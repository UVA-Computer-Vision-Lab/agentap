"""The Direct protocol's prompt and the parsers that read an answer back.

Every query in TrackingBench stores the prompt the paper sent, asking for target-image pixels (the `pixels`
convention). Models trained to point on a 0-1000 grid (Qwen, Gemma and others) were asked for that scale instead
(the `norm1000` convention): the same prompt with its coordinate rule and answer format replaced. A convention is a
prompt and its parser together, so a run names one of them, never the two halves separately.

Every parser returns native target-image pixels, {"id", "x", "y", "occluded"}, which is what `evaluate` scores.
"""
import json
import math
import re

# The coordinate rule and answer format of each convention, exactly as the paper's prompts state them.
RULES = {
    "pixels": "- Coordinates are native target-image pixels: origin (0, 0) at top-left, x right, y down,\n"
              "  0 <= x < {width}, 0 <= y < {height}.",
    "norm1000": "- Give each location as point_2d = [x, y] on a 0-1000 scale relative to that target image: x = 0 at the\n"
                "  left edge and 1000 at the right edge, y = 0 at the top edge and 1000 at the bottom edge.",
}
ANSWERS = {
    "pixels": 'Answer with JSON only, no other text:\n'
              '{{"targets":[{{"id":"<target id>","x":<number or null>,"y":<number or null>,\n'
              '"occluded":<true or false>}}]}}\n'
              'Use null for x and y whenever occluded is true.',
    "norm1000": 'Answer with JSON only, no other text:\n'
                '{{"targets":[{{"id":"<target id>","point_2d":[x, y],"occluded":<true or false>}}]}}\n'
                'Use null for point_2d whenever occluded is true.',
}
CONVENTIONS = tuple(RULES)


def prompt(query, convention="pixels"):
    """The Direct prompt of one query in a convention."""
    if convention not in RULES:
        raise ValueError(f"unknown convention {convention!r}; known: {', '.join(CONVENTIONS)}")
    text = query["prompt"]
    if convention == "pixels":
        return text
    size = {"width": query["width"], "height": query["height"]}
    for table in (RULES, ANSWERS):
        stored = table["pixels"].format(**size)
        if text.count(stored) != 1:
            raise ValueError(f"{query['id']}: the stored prompt does not have the expected pixel wording")
        text = text.replace(stored, table[convention].format(**size))
    return text


def _json_values(text):
    """JSON values in a reply, last first: fenced blocks, then balanced {...} or [...] spans."""
    found = re.findall(r"```(?:json)?\s*(.*?)```", text, flags=re.S)
    depth, start, spans = 0, None, []
    for index, char in enumerate(text):
        if char in "{[":
            if depth == 0:
                start = index
            depth += 1
        elif char in "}]" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                spans.append(text[start:index + 1])
                start = None
    for candidate in reversed(found + spans):
        try:
            yield json.loads(candidate)
        except ValueError:
            continue


def _rows(text, query):
    """The answer objects of a reply: a JSON object, an array, or {"targets": [...]}. A reply that is not JSON as a
    whole (reasoning, then the answer in a code fence) is read from its last JSON value."""
    stripped = text.strip()
    if stripped.startswith("```") and stripped.endswith("```"):
        stripped = "\n".join(stripped.splitlines()[1:-1])
    try:
        value = json.loads(stripped)
    except ValueError:
        value = next(_json_values(text), None)
        if value is None:
            raise ValueError("the reply holds no JSON answer") from None
    rows = value["targets"] if isinstance(value, dict) and "targets" in value else value
    rows = [rows] if isinstance(rows, dict) else rows
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("expected answer objects")
    if len(rows) == 1 and "id" not in rows[0]:
        rows[0]["id"] = query["id"]
    return rows


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse(text, query, convention="pixels"):
    """The answer to `query` in a reply, in target-image pixels. A malformed answer raises ValueError: it counts as
    unanswered, never as occluded."""
    rows = [row for row in _rows(text, query) if row.get("id") == query["id"]]
    if not rows:
        raise ValueError("the reply has no answer for this query's id")
    row = rows[0]
    if not isinstance(row.get("occluded"), bool):
        raise ValueError("occluded must be true or false")
    if row["occluded"]:
        return {"id": query["id"], "x": None, "y": None, "occluded": True}
    if convention == "norm1000":
        point = row.get("point_2d")
        if not isinstance(point, (list, tuple)) or len(point) != 2 or not all(_number(v) for v in point):
            raise ValueError("a visible answer needs point_2d = [x, y]")
        x, y = float(point[0]) * query["width"] / 1000.0, float(point[1]) * query["height"] / 1000.0
    else:
        if not (_number(row.get("x")) and _number(row.get("y"))):
            raise ValueError("a visible answer needs numeric x and y")
        x, y = float(row["x"]), float(row["y"])
    return {"id": query["id"], "x": x, "y": y, "occluded": False}
