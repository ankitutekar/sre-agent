"""Shaping tool output: compact JSON, size caps, and notes the model can act on.

Every result stays under the server's character cap (16,000 by default, D40). Two rules
keep the cap useful rather than just safe:

- **Cut at whole rows, and say so.** A result never ends mid-row; it reports how many rows
  matched, how many are shown, and how to narrow the query. The model can then ask a
  better question instead of guessing.
- **Clip long fields first.** One huge value (an attacker can make a request URL as long
  as they like) must not push every other row out of the result. Each string field is
  clipped to a few thousand characters, with a marker.
"""

import json

from pydantic import JsonValue

from sre_agent.tools.source import JsonObject

_ROWS_KEY = "rows"


def dumps(value: JsonValue) -> str:
    """Compact JSON (no spaces: more data fits under the cap). Non-ASCII text kept as is."""
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def clip_strings(value: JsonValue, max_chars: int) -> JsonValue:
    """The same value with every string longer than max_chars clipped, with a marker."""
    if isinstance(value, str):
        if len(value) <= max_chars:
            return value
        return f"{value[:max_chars]}…[clipped {len(value) - max_chars} characters]"
    if isinstance(value, list):
        return [clip_strings(item, max_chars) for item in value]
    if isinstance(value, dict):
        return {key: clip_strings(item, max_chars) for key, item in value.items()}
    return value


def capped_rows(
    envelope: JsonObject,
    rows: list[JsonObject],
    *,
    total: int,
    max_chars: int,
    field_max_chars: int,
    narrow_hint: str,
) -> str:
    """`envelope` plus as many whole rows as fit under max_chars, as one JSON object.

    `total` is how many rows matched before any limit; `rows` are the ones the caller
    would like to show (already limited). Anything left out is counted in a note.
    """
    pieces = [dumps(clip_strings(row, field_max_chars)) for row in rows]
    # Size the envelope with its longest possible note, so the rows' budget is safe.
    worst = {
        **envelope,
        "total_rows": total,
        "shown_rows": total,
        "note": _note(total, hint=narrow_hint),
    }
    budget = max_chars - len(dumps(worst)) - len(f',"{_ROWS_KEY}":[]')
    shown: list[str] = []
    used = 0
    for piece in pieces:
        cost = len(piece) + (1 if shown else 0)  # the comma between rows
        if used + cost > budget:
            break
        shown.append(piece)
        used += cost
    head: JsonObject = {**envelope, "total_rows": total, "shown_rows": len(shown)}
    if len(shown) < total:
        head["note"] = _note(total - len(shown), hint=narrow_hint)
    text = dumps(head)
    return f'{text[:-1]},"{_ROWS_KEY}":[{",".join(shown)}]}}'


def _note(missing: int, *, hint: str) -> str:
    return f"{missing} matching rows not shown. To see others: {hint}"


def capped_json(value: JsonValue, *, max_chars: int, field_max_chars: int) -> str:
    """A whole document (alert, ticket, metrics) as compact JSON, capped.

    Long fields are clipped first. If it is still too long, the text is cut with a marker,
    which leaves invalid JSON: rare, and better than a silent cut.
    """
    return capped_text(dumps(clip_strings(value, field_max_chars)), max_chars=max_chars)


def capped_text(text: str, *, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    marker = f"\n…[cut: {{}} more characters; the result is larger than {max_chars} characters]"
    keep = max_chars - len(marker.format(len(text)))
    return text[:keep] + marker.format(len(text) - keep)
