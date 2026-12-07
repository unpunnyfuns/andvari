"""Property test for migrations.

For schema pairs whose migration is fully mechanical, every document valid
under the old schema has to come out valid under the new one, and the input
has to stay as it was.
"""

import copy

import jsonschema
import pytest
from hypothesis import given, settings
from hypothesis_jsonschema import from_schema

from andvari.migrate import scaffold

CLOSED = {"type": "object", "additionalProperties": False}

PAIRS = {
    "property removed": (
        {
            **CLOSED,
            "properties": {"id": {"type": "integer"}, "note": {"type": "string"}},
        },
        {**CLOSED, "properties": {"id": {"type": "integer"}}},
    ),
    "required property added with default": (
        {**CLOSED, "properties": {"id": {"type": "integer"}}},
        {
            **CLOSED,
            "required": ["owner"],
            "properties": {
                "id": {"type": "integer"},
                "owner": {"type": "string", "default": "nobody"},
            },
        },
    ),
    "both inside array items": (
        {
            "type": "object",
            "properties": {
                "rows": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {
                        **CLOSED,
                        "properties": {"id": {"type": "integer"}, "note": {"type": "string"}},
                    },
                }
            },
        },
        {
            "type": "object",
            "properties": {
                "rows": {
                    "type": "array",
                    "maxItems": 3,
                    "items": {
                        **CLOSED,
                        "required": ["done"],
                        "properties": {
                            "id": {"type": "integer"},
                            "done": {"type": "boolean", "default": False},
                        },
                    },
                }
            },
        },
    ),
    "map values gain a required property": (
        {
            "type": "object",
            "maxProperties": 3,
            "additionalProperties": {
                "type": "object",
                "properties": {"size": {"type": "integer"}},
            },
        },
        {
            "type": "object",
            "maxProperties": 3,
            "additionalProperties": {
                "type": "object",
                "required": ["unit"],
                "properties": {
                    "size": {"type": "integer"},
                    "unit": {"type": "string", "default": "m"},
                },
            },
        },
    ),
    "properties moved into allOf": (
        {
            "type": "object",
            "maxProperties": 3,
            "properties": {"id": {"type": "integer"}, "note": {"type": "string"}},
            "allOf": [{"type": "object"}],
        },
        {
            "type": "object",
            "maxProperties": 3,
            "allOf": [
                {
                    "type": "object",
                    "properties": {"id": {"type": "integer"}, "note": {"type": "string"}},
                }
            ],
        },
    ),
    "object to array of it": (
        {**CLOSED, "properties": {"a": {**CLOSED, "properties": {"b": {"type": "integer"}}}}},
        {
            **CLOSED,
            "properties": {
                "a": {
                    "type": "array",
                    "items": {**CLOSED, "properties": {"b": {"type": "integer"}}},
                }
            },
        },
    ),
    "property hoisted one level": (
        {
            **CLOSED,
            "properties": {
                "a": {
                    **CLOSED,
                    "properties": {"b": {"type": "string"}, "c": {"type": "integer"}},
                }
            },
        },
        {
            **CLOSED,
            "properties": {
                "a": {**CLOSED, "properties": {"c": {"type": "integer"}}},
                "b": {"type": "string"},
            },
        },
    ),
    "discriminated union": (
        {
            "type": "object",
            "properties": {
                "pet": {
                    "oneOf": [
                        {
                            **CLOSED,
                            "required": ["kind"],
                            "properties": {
                                "kind": {"const": "cat"},
                                "name": {"type": "string"},
                                "legacy": {"type": "string"},
                            },
                        },
                        {
                            **CLOSED,
                            "required": ["kind"],
                            "properties": {"kind": {"const": "dog"}, "bark": {"type": "integer"}},
                        },
                    ]
                }
            },
        },
        {
            "type": "object",
            "properties": {
                "pet": {
                    "oneOf": [
                        {
                            **CLOSED,
                            "required": ["kind"],
                            "properties": {"kind": {"const": "cat"}, "name": {"type": "string"}},
                        },
                        {
                            **CLOSED,
                            "required": ["kind", "size"],
                            "properties": {
                                "kind": {"const": "dog"},
                                "bark": {"type": "integer"},
                                "size": {"type": "string", "default": "m"},
                            },
                        },
                    ]
                }
            },
        },
    ),
    "type dispatch": (
        {
            **CLOSED,
            "properties": {
                "value": {
                    "oneOf": [
                        {"type": "string"},
                        {
                            **CLOSED,
                            "properties": {"a": {"type": "integer"}, "b": {"type": "string"}},
                        },
                    ]
                }
            },
        },
        {
            **CLOSED,
            "properties": {
                "value": {
                    "oneOf": [
                        {"type": "string"},
                        {
                            **CLOSED,
                            "required": ["c"],
                            "properties": {
                                "a": {"type": "integer"},
                                "c": {"type": "boolean", "default": False},
                            },
                        },
                    ]
                }
            },
        },
    ),
    "recursive tree": (
        {
            **CLOSED,
            "properties": {
                "name": {"type": "string"},
                "weight": {"type": "integer"},
                "children": {"type": "array", "maxItems": 2, "items": {"$ref": "#"}},
            },
        },
        {
            **CLOSED,
            "required": ["label"],
            "properties": {
                "name": {"type": "string"},
                "label": {"type": "string", "default": ""},
                "children": {"type": "array", "maxItems": 2, "items": {"$ref": "#"}},
            },
        },
    ),
}


def unrolled(schema: object, root: dict, depth: int) -> object:
    """Replace each `$ref` to `#` with `root` nested `depth` levels deep, then with `false`.

    hypothesis-jsonschema cannot generate from a recursive reference, so
    documents are drawn from this bounded copy of the old schema. Each
    document it allows is also valid under the original.
    """
    if isinstance(schema, list):
        return [unrolled(item, root, depth) for item in schema]
    if not isinstance(schema, dict):
        return schema
    if schema.get("$ref") == "#":
        return unrolled(root, root, depth - 1) if depth > 0 else False
    return {key: unrolled(value, root, depth) for key, value in schema.items()}


@pytest.mark.parametrize(("old", "new"), PAIRS.values(), ids=PAIRS.keys())
def test_migrated_documents_validate(old: dict, new: dict) -> None:
    """A mechanical migration must turn every valid old document into a valid new one."""
    text = scaffold(old, new)
    assert "todo(" not in text[text.index("STEPS") :]
    namespace: dict = {}
    exec(text, namespace)
    migrate = namespace["migrate"]

    @settings(max_examples=50, deadline=None, derandomize=True)
    @given(from_schema(unrolled(old, old, 3)))
    def check(document: object) -> None:
        before = copy.deepcopy(document)
        jsonschema.validate(migrate(document), new)
        assert document == before

    check()


def test_properties_moved_into_all_of_need_no_steps() -> None:
    """Data stays where it is when only its schema moved into a branch, so nothing is dropped."""
    assert "STEPS = []\n" in scaffold(*PAIRS["properties moved into allOf"])
