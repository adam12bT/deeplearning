"""Everything the scene generator can draw, read from the generator itself.

The text interpreter learns every value from here, so a new biome in
datasets/generate_compositional.py reaches the LLM without editing the backend.
Whether the *live* model can already draw a value is checked separately.
"""
from datasets.generate_compositional import EXCLUDED, FIELDS, WORDS

ORDER = ('sky', 'landform', 'ground', 'water', 'objects')


def controls():
    return {field: list(FIELDS[field]) for field in ORDER}


def field_of(value):
    return next(field for field in ORDER if value in FIELDS[field])


def excluded(scene):
    """The rule a scene breaks, or None. scene: a dict of the five fields."""
    for rule in EXCLUDED:
        if all(scene.get(key) == value for key, value in rule.items()):
            return rule
    return None


def describe_rule(rule):
    return ' with '.join(f'{key}={value}' for key, value in rule.items())


def word_lines():
    return [f"{'/'.join(words)} -> {field_of(value)}={value}" for value, words in WORDS.items()
            if any(value in FIELDS[field] for field in ORDER)]
