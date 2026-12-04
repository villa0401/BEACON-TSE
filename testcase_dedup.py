"""Deduplicate collected test inputs while preserving their first occurrence."""


def deduplicate_by_input(items):
    seen = set()
    unique = []
    for item in items:
        value = item["input"] if isinstance(item, dict) else item
        if value not in seen:
            seen.add(value)
            unique.append(item)
    return unique
