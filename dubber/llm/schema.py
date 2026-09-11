from __future__ import annotations

import json
from typing import Any


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def schema_errors(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate the JSON-Schema subset used by provider response contracts."""
    errors: list[str] = []
    if "const" in schema and _canonical_json(value) != _canonical_json(schema["const"]):
        errors.append(f"{path}: value does not match const")
    enum = schema.get("enum")
    if isinstance(enum, list) and _canonical_json(value) not in {_canonical_json(item) for item in enum}:
        errors.append(f"{path}: value is not in enum")

    expected = schema.get("type")
    if expected == "object":
        if not isinstance(value, dict):
            return [f"{path}: expected object, got {type(value).__name__}"]
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            properties = {}
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}: missing required property {name}")
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in properties:
                    errors.append(f"{path}: unexpected property {name}")
        for name, child in properties.items():
            if name in value and isinstance(child, dict):
                errors.extend(schema_errors(value[name], child, f"{path}.{name}"))
        return errors
    if expected == "array":
        if not isinstance(value, list):
            return [f"{path}: expected array, got {type(value).__name__}"]
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(value) < min_items:
            errors.append(f"{path}: array has fewer than minItems={min_items}")
        if isinstance(max_items, int) and len(value) > max_items:
            errors.append(f"{path}: array has more than maxItems={max_items}")
        if schema.get("uniqueItems") is True:
            canonical_items = [_canonical_json(item) for item in value]
            if len(canonical_items) != len(set(canonical_items)):
                errors.append(f"{path}: array items must be unique")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                errors.extend(schema_errors(item, item_schema, f"{path}[{index}]"))
        return errors
    if expected == "string":
        if not isinstance(value, str):
            return [f"{path}: expected string, got {type(value).__name__}"]
        min_length = schema.get("minLength")
        max_length = schema.get("maxLength")
        if isinstance(min_length, int) and len(value) < min_length:
            errors.append(f"{path}: string is shorter than minLength={min_length}")
        if isinstance(max_length, int) and len(value) > max_length:
            errors.append(f"{path}: string is longer than maxLength={max_length}")
        return errors
    if expected == "boolean" and not isinstance(value, bool):
        return [f"{path}: expected boolean, got {type(value).__name__}"]
    if expected == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return [f"{path}: expected integer, got {type(value).__name__}"]
    elif expected == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return [f"{path}: expected number, got {type(value).__name__}"]
    else:
        return errors
    minimum = schema.get("minimum")
    maximum = schema.get("maximum")
    if isinstance(minimum, (int, float)) and value < minimum:
        errors.append(f"{path}: value is less than minimum={minimum}")
    if isinstance(maximum, (int, float)) and value > maximum:
        errors.append(f"{path}: value is greater than maximum={maximum}")
    return errors
