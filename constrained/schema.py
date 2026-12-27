"""A subset of JSON Schema turned into a regular expression for the text json.dumps would write.

Supported: objects (every listed property, in the listed order), arrays with minItems and maxItems, strings (with a
pattern or maxLength), enums, integers, numbers, booleans and null. Objects and arrays may nest. The separators are
the ones json.dumps uses, ", " and ": ".

Not supported, and refused: optional properties, keys in any order, recursion, exact integer ranges (minimum and
maximum only decide the sign and the number of digits).
"""

from __future__ import annotations

import json

SPECIAL = set("\\.[]{}()*+?|^$")


def literal(text):
    """A pattern that matches exactly this text."""
    return "".join("\\" + c if c in SPECIAL else c for c in text)


def to_pattern(schema):
    if "enum" in schema:
        return "(" + "|".join(literal(json.dumps(value)) for value in schema["enum"]) + ")"
    kind = schema.get("type")
    if kind == "string":
        inner = schema["pattern"] if "pattern" in schema else '[^"\\\\]{0,%d}' % schema.get("maxLength", 40)
        return '"(' + inner + ')"'
    if kind == "integer":
        digits = len(str(max(abs(schema.get("minimum", 0)), abs(schema.get("maximum", 10 ** 9 - 1)), 1)))
        sign = "" if schema.get("minimum", -1) >= 0 else "-?"
        return sign + "(0|[1-9][0-9]{0,%d})" % (digits - 1)
    if kind == "number":
        return "-?(0|[1-9][0-9]{0,8})(\\.[0-9]{1,6})?"
    if kind == "boolean":
        return "(true|false)"
    if kind == "null":
        return "null"
    if kind == "array":
        item, low, high = to_pattern(schema["items"]), schema.get("minItems", 0), schema.get("maxItems", 8)
        if high < low or high < 1:
            raise ValueError("an array needs maxItems of at least 1 and no smaller than minItems")
        some = item + "(, " + item + "){%d,%d}" % (max(low - 1, 0), high - 1)
        return "\\[" + (some if low > 0 else "(" + some + ")?") + "\\]"
    if kind == "object":
        if set(schema.get("required", schema["properties"])) != set(schema["properties"]):
            raise ValueError("every property must be required")
        parts = [literal(json.dumps(key)) + ": " + to_pattern(value) for key, value in schema["properties"].items()]
        return "\\{" + ", ".join(parts) + "\\}"
    raise ValueError(f"unsupported schema: {schema!r}")


def conforms(text, schema):
    """Whether a text is JSON of the schema's shape, checked by parsing it: the test that the pattern is right."""
    try:
        value = json.loads(text)
    except ValueError:
        return False
    return json.dumps(value) == text and _fits(value, schema)


def _fits(value, schema):
    import re
    if "enum" in schema:
        return value in schema["enum"]
    kind = schema.get("type")
    if kind == "string":
        return isinstance(value, str) and (re.fullmatch(schema["pattern"], value) is not None if "pattern" in schema else len(value) <= schema.get("maxLength", 40))
    if kind == "integer":
        digits = len(str(max(abs(schema.get("minimum", 0)), abs(schema.get("maximum", 10 ** 9 - 1)), 1)))
        return isinstance(value, int) and not isinstance(value, bool) and len(str(abs(value))) <= digits and (value >= 0 or schema.get("minimum", -1) < 0)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "null":
        return value is None
    if kind == "array":
        return isinstance(value, list) and schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", 8) and all(_fits(v, schema["items"]) for v in value)
    if kind == "object":
        return isinstance(value, dict) and list(value) == list(schema["properties"]) and all(_fits(value[k], s) for k, s in schema["properties"].items())
    return False
