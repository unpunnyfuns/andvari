"""Tests for the comparison.

Each test is here for a reason that is written above it. The reasons fall into
three groups: the severity table is the tool's stated opinion and must not
drift; the reference and flattening steps must not lose anything on the way;
and, above all, no edit to a schema may pass unnoticed.
"""

import copy
import hashlib

import pytest

from andvari import SchemaError, diff, fingerprint, flatten, inline_refs


def obj(**properties: object) -> dict:
    """Build an object schema with the given properties, to keep cases short."""
    return {"type": "object", "properties": properties}


def found(old: dict, new: dict) -> list[tuple]:
    """Run the diff and keep what the tests care about, dropping the wording."""
    return [(c.path, c.keyword, c.severity) for c in diff(old, new)]


# The severity table: old schema, new schema, and the one change expected.
#
# This is the specification in executable form. Every rule is listed in both
# directions, because a rule is only right if tightening and loosening come
# out differently. If someone changes a severity, a row here has to change
# with it, and that makes the change a visible decision.
RULES = [
    # Annotations describe a field. Adding, removing or editing them cannot
    # affect data, but whoever displays the field wants to know.
    ({}, {"title": "A"}, ("/", "title", "annotation")),
    ({"description": "A"}, {}, ("/", "description", "annotation")),
    ({"default": 1}, {"default": 2}, ("/", "default", "annotation")),
    # A field that becomes required rejects data that left it out.
    # A field that stops being required rejects nothing new.
    (obj(a={}), {**obj(a={}), "required": ["a"]}, ("/a", "required", "breaking")),
    ({**obj(a={}), "required": ["a"]}, obj(a={}), ("/a", "required", "compatible")),
    # A type change is harmless only when every old type is still allowed.
    # `number` includes `integer`, and adding `null` to the list widens it.
    ({"type": "integer"}, {"type": "number"}, ("/", "type", "compatible")),
    ({"type": "number"}, {"type": "integer"}, ("/", "type", "breaking")),
    ({"type": "string"}, {"type": ["string", "null"]}, ("/", "type", "compatible")),
    ({"type": ["string", "null"]}, {"type": "string"}, ("/", "type", "breaking")),
    ({}, {"type": "string"}, ("/", "type", "breaking")),
    ({"type": "string"}, {}, ("/", "type", "compatible")),
    # A new enum value is a warning, not merely compatible: old data is fine,
    # but there is a new choice to show. A value taken away is breaking.
    ({"enum": [1]}, {"enum": [1, 2]}, ("/", "enum", "warning")),
    ({"enum": [1, 2]}, {"enum": [1]}, ("/", "enum", "breaking")),
    ({}, {"enum": [1]}, ("/", "enum", "breaking")),
    ({"enum": [1]}, {}, ("/", "enum", "compatible")),
    # Lower bounds: raising or adding one narrows, lowering or removing widens.
    ({"minimum": 1}, {"minimum": 2}, ("/", "minimum", "breaking")),
    ({"minLength": 2}, {"minLength": 1}, ("/", "minLength", "compatible")),
    ({}, {"minItems": 1}, ("/", "minItems", "breaking")),
    ({"minItems": 1}, {}, ("/", "minItems", "compatible")),
    # Upper bounds are the mirror image. They are tested separately because
    # getting the direction backwards for one of the two sets is the obvious
    # mistake to make.
    ({"maximum": 2}, {"maximum": 1}, ("/", "maximum", "breaking")),
    ({"maxLength": 1}, {"maxLength": 2}, ("/", "maxLength", "compatible")),
    ({}, {"maxItems": 1}, ("/", "maxItems", "breaking")),
    ({"maxItems": 1}, {}, ("/", "maxItems", "compatible")),
    # A bound that is not a number (older drafts used a boolean here) is not
    # understood, so it must never be waved through as a loosening.
    ({"exclusiveMinimum": True}, {"exclusiveMinimum": 0}, ("/", "exclusiveMinimum", "breaking")),
    # Keywords without a rule are breaking in every direction, removal
    # included. The tool does not know what they mean, so a person must look.
    ({}, {"pattern": "a"}, ("/", "pattern", "breaking")),
    ({"pattern": "a"}, {}, ("/", "pattern", "breaking")),
    ({"oneOf": [{}]}, {"oneOf": [{}, {}]}, ("/", "oneOf", "breaking")),
    # Whole fields: a new required field and a removed field block, a new
    # optional field only warns.
    (obj(), {**obj(a={}), "required": ["a"]}, ("/a", None, "breaking")),
    (obj(), obj(a={}), ("/a", None, "warning")),
    (obj(a={}), obj(), ("/a", None, "breaking")),
    # An item schema appearing on an array constrains items that were free
    # before, and one disappearing is a removed path like any other.
    ({}, {"items": {}}, ("/*", None, "breaking")),
    ({"items": {}}, {}, ("/*", None, "breaking")),
]


@pytest.mark.parametrize(("old", "new", "expected"), RULES)
def test_severity_rules(old: dict, new: dict, expected: tuple) -> None:
    """Each row yields exactly its one expected change, and nothing besides."""
    assert found(old, new) == [expected]


def test_nested_property_and_items() -> None:
    """A change deep inside is reported at its own path.

    The rule table only uses flat schemas. This checks that paths are built
    correctly through nested objects and through arrays, since a wrong path
    would send someone to the wrong field.
    """
    assert found(obj(a=obj(b={})), obj(a=obj(b={"type": "string"}))) == [
        ("/a/b", "type", "breaking")
    ]
    old, new = {"items": {"type": "string"}}, {"items": {"type": "integer"}}
    assert found(old, new) == [("/*", "type", "breaking")]


def test_only_topmost_path_of_a_subtree() -> None:
    """Adding or removing an object is one change, not one per field inside it.

    Without this a removed section with thirty fields would print thirty-one
    lines that all say the same thing.
    """
    nested = obj(a=obj(b=obj(c={}), d={"items": {}}))
    assert found(obj(), nested) == [("/a", None, "warning")]
    assert found(nested, obj()) == [("/a", None, "breaking")]


def test_flatten_keeps_everything_visible() -> None:
    """Awkward input is recorded somewhere instead of being dropped.

    These are the places where flattening could quietly lose information, and
    lost information is a change that can no longer be detected.
    """
    # Required names with no declared property have no row of their own.
    assert flatten({"required": ["x"], **obj(a={})})["/"]["required names"] == ["x"]
    # A `required` that is not a list is kept as it is.
    assert flatten({"required": True})["/"]["required names"] is True
    # A schema may be a bare boolean.
    assert flatten(obj(a=True))["/a"] == {"required": False, "schema": True}
    # A slash or tilde in a property name must not be mistaken for nesting.
    assert "/a~1b~0c" in flatten(obj(**{"a/b~c": {}}))
    # A property named `*` would share its path with the array items.
    with pytest.raises(SchemaError):
        flatten({**obj(**{"*": {}}), "items": {}})


DEFS = {"$defs": {"s": {"type": "string"}, "t": {"$ref": "#/$defs/s"}, "a/b": {"minimum": 1}}}


@pytest.mark.parametrize(
    ("node", "expected"),
    [
        # The plain case.
        ({"$ref": "#/$defs/s"}, {"type": "string"}),
        # A reference to a reference is followed to the end.
        ({"$ref": "#/$defs/t"}, {"type": "string"}),
        # `~1` in a reference stands for a slash in the definition's name.
        ({"$ref": "#/$defs/a~1b"}, {"minimum": 1}),
        # Keywords beside the reference that do not clash are merged in.
        ({"$ref": "#/$defs/s", "maxLength": 3}, {"type": "string", "maxLength": 3}),
        # Keywords that clash are kept side by side. Merging would let one
        # overwrite the other, and a later change to the overwritten one
        # would then go unseen.
        (
            {"$ref": "#/$defs/s", "type": "number"},
            {"allOf": [{"type": "string"}, {"type": "number"}]},
        ),
        # Something shaped like a reference inside `enum` is a data value.
        ({"enum": [{"$ref": "#/nowhere"}]}, {"enum": [{"$ref": "#/nowhere"}]}),
    ],
)
def test_inline_refs(node: dict, expected: dict) -> None:
    """References are replaced by their targets, and the input is left alone.

    The diff compares fields, so a definition used in three places has to
    appear in all three for a change to it to be reported at each.
    """
    schema = {**obj(a=node), **DEFS}
    before = copy.deepcopy(schema)
    assert inline_refs(schema) == obj(a=expected)
    # The caller's schema must come back untouched: it is fingerprinted later.
    assert schema == before


def test_cycle_terminates() -> None:
    """A schema that refers to itself is expanded once and then stops.

    Tree-shaped data is described this way. Without the stop, expanding it
    would never finish.
    """
    node = obj(next={"$ref": "#/$defs/node"})
    schema = {**obj(root={"$ref": "#/$defs/node"}), "$defs": {"node": node}}
    assert inline_refs(schema) == obj(root=node)


@pytest.mark.parametrize("ref", ["other.json#/a", "#/$defs/missing", "#anchor"])
def test_remote_and_unresolvable_refs_raise(ref: str) -> None:
    """A reference that cannot be followed is an error, not something to skip.

    Skipping it would leave part of the schema uncompared while still
    reporting a clean result.
    """
    with pytest.raises(SchemaError):
        inline_refs({"$ref": ref, "$defs": {}})


def test_fingerprint_ignores_key_order_and_whitespace() -> None:
    """Two spellings of the same schema have the same fingerprint.

    A third party re-saving a file with its keys in another order has not
    changed anything, and must not fail a build. The expected value is written
    out by hand so that the canonical form itself is pinned down too: if it
    ever changed, every stored fingerprint would stop matching.
    """
    expected = hashlib.sha256('{"a":[1,"é"],"b":1}'.encode()).hexdigest()
    assert fingerprint({"b": 1, "a": [1, "é"]}) == fingerprint({"a": [1, "é"], "b": 1}) == expected


# A schema with one of everything the tool has to cope with: required fields,
# an enum, bounds, an array, a nested object, a `oneOf`, an `if`/`then`,
# references with and without keywords beside them, a recursive definition,
# and a definition that nothing uses.
SAMPLE = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["id", "kind"],
    "properties": {
        "id": {"type": "integer", "minimum": 1},
        "kind": {"enum": ["a", "b"]},
        "name": {"$ref": "#/$defs/name"},
        "label": {"$ref": "#/$defs/label", "description": "shown", "maxLength": 40},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
        "owner": {"type": "object", "properties": {"email": {"type": "string", "format": "email"}}},
        "value": {"oneOf": [{"type": "string"}, {"type": "number", "exclusiveMaximum": 10}]},
        "tree": {"$ref": "#/$defs/node"},
    },
    "if": {"properties": {"kind": {"const": "a"}}},
    "then": {"required": ["name"]},
    "$defs": {
        "name": {"type": "string", "title": "Name", "minLength": 1},
        "label": {"type": "string", "description": "a label"},
        "node": {"type": "object", "properties": {"children": {"items": {"$ref": "#/$defs/node"}}}},
        "unused": {"type": "boolean"},
    },
}


def edits(node: object, where: tuple = ()) -> list[tuple[tuple, object]]:
    """Return every single small edit of a JSON value, with where it was made.

    For an object: one extra key, each key removed, and every edit of each
    value. For a list: one extra element, and every edit of each element. For
    a scalar: a different value of the same kind. Each result is a full copy
    of the input with exactly one thing different.
    """
    if isinstance(node, dict):
        result = [((*where, "added"), {**node, "added": 1})]
        for key, value in node.items():
            result.append(((*where, key), {k: v for k, v in node.items() if k != key}))
            result += [(w, {**node, key: e}) for w, e in edits(value, (*where, key))]
        return result
    if isinstance(node, list):
        result = [((*where, len(node)), [*node, "appended"])]
        for index, value in enumerate(node):
            result += [
                (w, [*node[:index], e, *node[index + 1 :]])
                for w, e in edits(value, (*where, index))
            ]
        return result
    if isinstance(node, bool):
        return [(where, not node)]
    return [(where, node + 1 if isinstance(node, int | float) else f"{node}x")]


def test_every_edit_outside_unreferenced_definitions_is_reported() -> None:
    """The reason the tool exists: no change gets through unnoticed.

    Every other test checks a case somebody thought of. This one does not rely
    on anyone thinking of the case. It makes every possible single edit to the
    sample schema, one at a time, and requires the diff to report something
    for each.
    """
    checked = 0
    for where, edited in edits(SAMPLE):
        # The one documented blind spot: a definition nothing refers to is
        # dropped before comparing. The fingerprint still catches it.
        unreferenced = where[:2] in (("$defs", "unused"), ("$defs", "added"))
        if unreferenced or fingerprint(edited) == fingerprint(SAMPLE):
            continue
        try:
            changes = diff(SAMPLE, edited)
        except SchemaError:
            # Some edits break a reference. Refusing those loudly is correct,
            # and is covered by its own test.
            continue
        assert changes, where
        checked += 1
    # Guards the test itself: if the skips above ever swallowed most of the
    # edits, the loop would pass while checking next to nothing.
    assert checked >= 100
