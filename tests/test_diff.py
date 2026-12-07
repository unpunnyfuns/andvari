"""Tests for the comparison.

Each test is here for a reason that is written above it. The reasons fall into
three groups: the severity table is the tool's stated opinion and must not
drift; the reference and flattening steps must not lose anything on the way;
and, above all, no edit to a schema may pass unnoticed.
"""

import copy
import hashlib
import time

import pytest

from andvari import MISSING, SchemaError, diff, fingerprint, flatten, inline_refs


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
    # Any keyword that is not a validation keyword is an annotation, whoever
    # defined it.
    ({}, {"x-foo": 1}, ("/", "x-foo", "annotation")),
    ({"deprecated": False}, {"deprecated": True}, ("/", "deprecated", "annotation")),
    ({"readOnly": True}, {}, ("/", "readOnly", "annotation")),
    # A validation keyword without a rule of its own is breaking when added
    # or changed, since the tool does not know what the change means. Removing
    # one only takes a constraint away, because constraints are conjunctive.
    ({}, {"pattern": "a"}, ("/", "pattern", "breaking")),
    ({"pattern": "a"}, {"pattern": "b"}, ("/", "pattern", "breaking")),
    ({"pattern": "a"}, {}, ("/", "pattern", "compatible")),
    ({}, {"multipleOf": 2}, ("/", "multipleOf", "breaking")),
    ({"multipleOf": 2}, {}, ("/", "multipleOf", "compatible")),
    ({"format": "email"}, {}, ("/", "format", "compatible")),
    ({}, {"format": "email"}, ("/", "format", "breaking")),
    # Some removals widen what another keyword applies to: `additionalProperties`
    # or `items` then cover more, and `minContains` falls back to 1. A new
    # `$schema` changes the dialect, in every direction.
    ({"properties": []}, {}, ("/", "properties", "breaking")),
    ({"patternProperties": {}}, {}, ("/", "patternProperties", "breaking")),
    ({"prefixItems": []}, {}, ("/", "prefixItems", "breaking")),
    ({"minContains": 0}, {}, ("/", "minContains", "breaking")),
    ({"$schema": "a"}, {}, ("/", "$schema", "breaking")),
    ({}, {"$schema": "a"}, ("/", "$schema", "breaking")),
    ({"$schema": "a"}, {"$schema": "b"}, ("/", "$schema", "breaking")),
    # Required names that no property declares: dropping names loosens,
    # demanding a new one does not.
    ({"required": ["a"]}, {}, ("/", "required names", "compatible")),
    ({}, {"required": ["a"]}, ("/", "required names", "breaking")),
    ({"required": ["a", "b"]}, {"required": ["a"]}, ("/", "required names", "compatible")),
    ({"required": ["a"]}, {"required": ["b"]}, ("/", "required names", "breaking")),
    # A `oneOf` or `anyOf` branch is an alternative: a new one accepts more
    # but is a new shape to handle, like a new enum value, and a lost one
    # rejects data that matched it. An `allOf` branch is a condition, so the
    # directions are reversed.
    ({"oneOf": [{}]}, {"oneOf": [{}, {}]}, ("/oneOf:1", None, "warning")),
    ({"anyOf": [{}, {}]}, {"anyOf": [{}]}, ("/anyOf:1", None, "breaking")),
    ({"allOf": [{}]}, {"allOf": [{}, {}]}, ("/allOf:1", None, "breaking")),
    ({"allOf": [{}, {}]}, {"allOf": [{}]}, ("/allOf:1", None, "compatible")),
    # A combinator appearing on a node is new conditions on it, whatever its
    # kind; one disappearing only takes conditions away. Either is one change
    # on the node, not one per branch.
    ({}, {"oneOf": [{}, {}]}, ("/", "oneOf", "breaking")),
    ({"allOf": [{}, {}]}, {}, ("/", "allOf", "compatible")),
    # An empty list has no branches and stays a whole value. Going from it to
    # branches or back is still exactly one change.
    ({"oneOf": []}, {"oneOf": [{}]}, ("/", "oneOf", "breaking")),
    ({"anyOf": [{}]}, {"anyOf": []}, ("/", "anyOf", "breaking")),
    ({"oneOf": []}, {}, ("/", "oneOf", "compatible")),
    # Whole fields: a new required field and a removed field block, a new
    # optional field only warns.
    (obj(), {**obj(a={}), "required": ["a"]}, ("/a", None, "breaking")),
    (obj(), obj(a={}), ("/a", None, "warning")),
    (obj(a={}), obj(), ("/a", None, "breaking")),
    # An item schema appearing on an array constrains items that were free
    # before, and one disappearing is a removed path like any other.
    ({}, {"items": {}}, ("/*", None, "breaking")),
    ({"items": {}}, {}, ("/*", None, "breaking")),
    # The same holds for a schema for the other properties, for a pattern and
    # for an element of a tuple: values that were free are now constrained.
    ({}, {"additionalProperties": {}}, ("/~", None, "breaking")),
    ({"additionalProperties": {}}, {}, ("/~", None, "breaking")),
    ({}, {"patternProperties": {"^x": {}}}, ("/~{^x}", None, "breaking")),
    ({"patternProperties": {"^x": {}}}, {}, ("/~{^x}", None, "breaking")),
    ({}, {"prefixItems": [{}]}, ("/~[0]", None, "breaking")),
    ({"prefixItems": [{}, {}]}, {"prefixItems": [{}]}, ("/~[1]", None, "breaking")),
    # A boolean `additionalProperties` holds no schema, so it is a keyword.
    ({}, {"additionalProperties": False}, ("/", "additionalProperties", "breaking")),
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


def test_change_inside_a_followed_keyword() -> None:
    """A change inside a map value, a pattern or a tuple element is reported at its own path.

    The keyword rules apply there as anywhere else, so a loosening is not
    reported as breaking only because it sits inside one of these keywords.
    """
    old = obj(meta={"additionalProperties": obj(n={})})
    new = obj(meta={"additionalProperties": obj(n={"maxLength": 9})})
    assert found(old, new) == [("/meta/~/n", "maxLength", "breaking")]
    old, new = (
        {"patternProperties": {"^x": {"type": "integer"}}},
        {"patternProperties": {"^x": {"type": "number"}}},
    )
    assert found(old, new) == [("/~{^x}", "type", "compatible")]
    old, new = {"prefixItems": [{"enum": [1]}]}, {"prefixItems": [{"enum": [1, 2]}]}
    assert found(old, new) == [("/~[0]", "enum", "warning")]


def test_followed_keyword_paths() -> None:
    """Each schema inside these keywords gets a path of its own, escaped like a name.

    A pattern is a regex and may hold `/` or `~`. Unescaped, a slash would
    read as nesting and the path would point somewhere else.
    """
    schema = obj(
        meta={"additionalProperties": obj(name={})},
        headers={"patternProperties": {"^a/b~c": obj(value={}), "^x-": {}}},
        pair={"prefixItems": [{}, True]},
    )
    assert [path for path in flatten(schema) if path != "/"] == [
        "/meta",
        "/meta/~",
        "/meta/~/name",
        "/headers",
        "/headers/~{^a~1b~0c}",
        "/headers/~{^a~1b~0c}/value",
        "/headers/~{^x-}",
        "/pair",
        "/pair/~[0]",
        "/pair/~[1]",
    ]


def test_property_named_like_a_followed_keyword_is_a_property() -> None:
    """A property named `~`, `~[0]` or `~{x}` does not share a path with the keywords.

    `escape` writes its `~` as `~0`, so the two paths differ and both rows
    survive. Otherwise flattening would refuse a valid schema.
    """
    schema = {
        **obj(**{"~": {}, "~[0]": {}, "~{x}": {}}),
        "additionalProperties": {},
        "patternProperties": {"x": {}},
        "prefixItems": [{}],
    }
    assert set(flatten(schema)) == {"/", "/~0", "/~0[0]", "/~0{x}", "/~", "/~{x}", "/~[0]"}


def test_only_topmost_path_of_a_subtree() -> None:
    """Adding or removing an object is one change, not one per field inside it.

    Without this a removed section with thirty fields would print thirty-one
    lines that all say the same thing.
    """
    nested = obj(a=obj(b=obj(c={}), d={"items": {}}))
    assert found(obj(), nested) == [("/a", None, "warning")]
    assert found(nested, obj()) == [("/a", None, "breaking")]


def test_change_inside_a_branch() -> None:
    """A change inside a branch is reported at the branch, with the normal rules.

    Otherwise a one-word edit deep inside a `oneOf` would only say that the
    whole `oneOf` changed, and somebody would have to diff it by hand.
    """
    old = obj(pet={"oneOf": [obj(name={}), {"type": "string"}]})
    new = obj(pet={"oneOf": [obj(name={"maxLength": 9}), {"type": "string"}]})
    assert found(old, new) == [("/pet/oneOf:0/name", "maxLength", "breaking")]
    # Combinators nest, and `required` inside a branch works as anywhere else.
    old = {"allOf": [{"anyOf": [{"required": ["a"]}]}]}
    new = {"allOf": [{"anyOf": [{"required": ["b"]}]}]}
    assert found(old, new) == [("/allOf:0/anyOf:0", "required names", "breaking")]


@pytest.mark.parametrize(
    ("branches", "paths"),
    [
        # A `const` names the branch, as is for a string, in canonical JSON
        # otherwise, and escaped like a property name.
        ([{"const": "cat"}, {"const": 1}, {"const": "a/b"}], ["cat", "1", "a~1b"]),
        # A string `title` names it when there is no `const`.
        ([{"title": "Cat"}, {"title": 1}, True], ["Cat", "1", "2"]),
        # Names that clash cannot tell branches apart, so all use the index,
        # including a clash between a name and another branch's index.
        ([{"const": "x"}, {"title": "x"}], ["0", "1"]),
        ([{}, {"const": "0"}], ["0", "1"]),
        # A single-value `enum` is a `const` by another spelling.
        ([{"enum": ["cat"]}, {"enum": [1]}, {"enum": [1, 2]}], ["cat", "1", "2"]),
    ],
)
def test_branch_labels(branches: list, paths: list) -> None:
    """Branches are named by what they are where possible, by position otherwise.

    The name is what pairs a branch in the old schema with one in the new.
    """
    assert [p for p in flatten({"oneOf": branches}) if p != "/"] == [f"/oneOf:{p}" for p in paths]


def test_reordered_named_branches_are_unchanged() -> None:
    """Moving named branches around is not a change.

    A third party inserting a branch at the top, or sorting them, would
    otherwise make every branch look removed and added again.
    """
    cat, dog = {"title": "cat", "type": "object"}, {"title": "dog", "type": "string"}
    assert found({"anyOf": [cat, dog]}, {"anyOf": [dog, cat]}) == []
    assert found({"anyOf": [cat]}, {"anyOf": [dog, cat]}) == [("/anyOf:dog", None, "warning")]


def test_only_topmost_path_through_branches() -> None:
    """The one-change-per-subtree rule holds across branches too.

    A property inside a new branch is part of the branch, and the branches of
    a new property are part of the property.
    """
    old = {"oneOf": [{"title": "a"}]}
    new = {"oneOf": [{"title": "a"}, {**obj(x={}), "title": "b", "required": ["x"]}]}
    assert found(old, new) == [("/oneOf:b", None, "warning")]
    assert found(obj(), obj(p={"allOf": [obj(x={})]})) == [("/p", None, "warning")]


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
    # A property named like a branch would share its path with the branch.
    with pytest.raises(SchemaError):
        flatten({**obj(**{"oneOf:0": {}}), "oneOf": [{}]})
    # A combinator that is not a non-empty list has no branches to follow.
    assert flatten({"oneOf": []}) == {"/": {"required": False, "oneOf": []}}
    assert flatten({"anyOf": {}}) == {"/": {"required": False, "anyOf": {}}}
    # Nor does a boolean `additionalProperties`, an empty `patternProperties`
    # or an empty `prefixItems`, so each stays on the row.
    whole = {"additionalProperties": True, "patternProperties": {}, "prefixItems": []}
    assert flatten(whole) == {"/": {"required": False, **whole}}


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
        # A keyword that repeats the target's own value overwrites nothing,
        # so it is merged as well.
        (
            {"$ref": "#/$defs/s", "type": "string", "maxLength": 3},
            {"type": "string", "maxLength": 3},
        ),
        # Keywords that clash with a different value are kept side by side.
        # Merging would let one overwrite the other, and a later change to
        # the overwritten one would then go unseen.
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


def test_reference_repeating_its_target() -> None:
    """Repeating a keyword the target already has, with the same value, is no change.

    Schemas often restate the type next to a reference. Reporting that as a
    new `allOf` would fail a build over nothing. A different value is still
    a real condition beside the target and is reported.
    """
    defs = {"$defs": {"s": {"type": "string"}}}
    old = {**obj(a={"$ref": "#/$defs/s"}), **defs}
    assert found(old, {**obj(a={"$ref": "#/$defs/s", "type": "string"}), **defs}) == []
    assert found(old, {**obj(a={"$ref": "#/$defs/s", "type": "number"}), **defs}) == [
        ("/a", "allOf", "breaking"),
        ("/a", "type", "compatible"),
    ]


def test_cycle_terminates() -> None:
    """A schema that refers to itself is expanded once and then stops.

    Tree-shaped data is described this way. Without the stop, expanding it
    would never finish.
    """
    node = obj(next={"$ref": "#/$defs/node"})
    schema = {**obj(root={"$ref": "#/$defs/node"}), "$defs": {"node": node}}
    assert inline_refs(schema) == obj(root=node)


def test_self_recursion_has_no_definition_rows() -> None:
    """A definition that only contains itself is still inlined at each use.

    Only definitions that refer to each other are compared under a `#` path.
    A tree keeps its rows at the places that use it, as before.
    """
    node = obj(name={}, next={"$ref": "#/$defs/node"})
    old = {**obj(root={"$ref": "#/$defs/node"}), "$defs": {"node": node}}
    new = copy.deepcopy(old)
    del new["$defs"]["node"]["properties"]["name"]
    assert found(old, new) == [("/root/name", None, "breaking")]


def web(count: int) -> dict:
    """Build `count` definitions that each refer to every one of them, used at `/x`."""
    names = [f"d{index}" for index in range(count)]
    definition = obj(**{name: {"$ref": f"#/$defs/{name}"} for name in names})
    return {**obj(x={"$ref": "#/$defs/d0"}), "$defs": {name: definition for name in names}}


def test_mutual_recursion_is_compared_once_per_definition() -> None:
    """Definitions that all refer to each other are compared quickly, each change once.

    Inlining them would unroll every order of the cycle, which took minutes
    on eight definitions. They stay a `$ref`, so a change inside one is one
    row of that definition, not one per place it is reached.
    """
    old = web(8)
    new = copy.deepcopy(old)
    new["$defs"]["d3"] = obj(**old["$defs"]["d3"]["properties"], extra={"type": "string"})
    start = time.perf_counter()
    assert found(old, new) == [("#/$defs/d3/extra", None, "warning")]
    assert time.perf_counter() - start < 2


def pair(**extra: object) -> dict:
    """Build definitions `a` and `b` that refer to each other, both used at `/x` and `/y`."""
    a = obj(b={"$ref": "#/$defs/b"}, **extra)
    b = obj(a={"$ref": "#/$defs/a"})
    return {**obj(x={"$ref": "#/$defs/a"}, y={"$ref": "#/$defs/a"}), "$defs": {"a": a, "b": b}}


def test_change_in_a_cycle_reports_once_not_per_use() -> None:
    """A change inside a cycle used in two places is one change at the definition."""
    assert found(pair(), pair(n={"type": "string"})) == [("#/$defs/a/n", None, "warning")]


def test_pointing_to_another_definition_is_a_ref_change() -> None:
    """A place that refers to a different definition of a cycle has its `$ref` changed."""
    new = pair()
    new["properties"]["y"] = {"$ref": "#/$defs/b"}
    assert found(pair(), new) == [("/y", "$ref", "breaking")]


def test_cycle_removed_reports_each_definition_removed() -> None:
    """A cycle of definitions gone from the new version shows as removed at its `#` paths."""
    new = obj(x={"type": "string"}, y={"type": "string"})
    assert ("#/$defs/a", None, "breaking") in found(pair(), new)
    assert ("#/$defs/b", None, "breaking") in found(pair(), new)


def test_single_value_enum_branch_keeps_its_const_label() -> None:
    """Rewriting `{"enum": ["x"]}` as `{"const": "x"}` does not move the branch.

    Both say the same thing, so a third party switching spelling must not
    look like a branch removed and another added.
    """
    old = {"oneOf": [{"enum": ["x"]}, {"enum": [{"a": 1}]}]}
    new = {"oneOf": [{"const": "x"}, {"const": {"a": 1}}]}
    changes = diff(old, new)
    assert {c.path for c in changes} == {"/oneOf:x", '/oneOf:{"a":1}'}
    assert all(c.keyword in ("enum", "const") for c in changes)


def test_property_named_like_a_data_keyword_is_expanded() -> None:
    """A property called `default` or `enum` holds a schema, and its `$ref` is followed.

    Only the values of the data keywords are data. Skipping a property by its
    name would hide a change inside the definition it refers to, and let a
    broken reference there pass.
    """
    defs = {"definitions": {"d": {"type": "string"}}}
    old = {**obj(default={"$ref": "#/definitions/d"}), **defs}
    assert inline_refs(old) == obj(default={"type": "string"})
    new = {**old, "definitions": {"d": {"type": "integer"}}}
    assert found(old, new) == [("/default", "type", "breaking")]
    with pytest.raises(SchemaError):
        inline_refs(obj(enum={"$ref": "#/definitions/missing"}))


@pytest.mark.parametrize(
    ("ref", "expected"),
    [
        # A pointer may run through an array by index.
        ("#/definitions/d/anyOf/0", {"type": "string"}),
        ("#/definitions/d/items/1", {"minimum": 1}),
        # The fragment is percent-encoded, decoded before `~` escapes.
        ("#/definitions/a%3Ab", {"type": "null"}),
        ("#/definitions/c%25d", {"type": "boolean"}),
        ("#/definitions/e~1f%7E0", {"maxLength": 1}),
    ],
)
def test_pointer_forms(ref: str, expected: dict) -> None:
    """References follow RFC 6901 as written in a URI fragment.

    Real schemas point into lists and percent-encode names. Refusing those
    would make a valid schema impossible to compare.
    """
    definitions = {
        "d": {"anyOf": [{"type": "string"}], "items": [{}, {"minimum": 1}]},
        "a:b": {"type": "null"},
        "c%d": {"type": "boolean"},
        "e/f~": {"maxLength": 1},
    }
    assert inline_refs({"$ref": ref, "definitions": definitions}) == expected


@pytest.mark.parametrize(
    "ref",
    [
        "other.json#/a",
        "#/$defs/missing",
        "#anchor",
        "#/$defs/list/01",
        "#/$defs/list/2",
        "#/$defs/list/-",
        "#/$defs/list/x",
    ],
)
def test_remote_and_unresolvable_refs_raise(ref: str) -> None:
    """A reference that cannot be followed is an error, not something to skip.

    Skipping it would leave part of the schema uncompared while still
    reporting a clean result.
    """
    with pytest.raises(SchemaError):
        inline_refs({"$ref": ref, "$defs": {"list": [{}, {}]}})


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
# an enum, bounds, an array, a nested object, a `oneOf` with unnamed branches,
# an `anyOf` with branches named by `const` and `title`, an `if`/`then`,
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
        "shape": {"anyOf": [{"const": "circle"}, {"title": "Box", "required": ["w"]}]},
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


def test_property_named_like_a_branch_is_a_property() -> None:
    """A property may be called `allOf:x`, which is also how a branch path ends.

    Removing an `allOf` branch is compatible, while removing a property is
    breaking. Telling the two apart by the path text would give the property
    the wrong severity, so the row itself says whether it is a branch.
    """
    old = {"properties": {"allOf:x": {"type": "string"}, "a": {}}}
    new = {"properties": {"a": {}}}
    assert [change.severity for change in diff(old, new)] == ["breaking"]
    assert [change.reason for change in diff(new, old)] == ["optional property added"]


def test_changes_carry_old_and_new_values() -> None:
    """A change says what was there before and after, not only that it differs.

    Whoever writes a migration needs the two values: a field shortened from
    200 to 100 characters is handled differently from one shortened to 10.
    `MISSING` marks the side with nothing, because `None` is a value a schema
    can really hold.
    """
    old = {"properties": {"note": {"maxLength": 200}, "gone": {"type": "string"}}}
    new = {"properties": {"note": {"maxLength": 100, "const": None}, "id": {"type": "integer"}}}
    found = {(change.path, change.keyword): (change.old, change.new) for change in diff(old, new)}
    assert found == {
        ("/note", "maxLength"): (200, 100),
        ("/note", "const"): (MISSING, None),
        ("/gone", None): ({"required": False, "type": "string"}, MISSING),
        ("/id", None): (MISSING, {"required": False, "type": "integer"}),
    }


def test_combinator_changes_carry_their_branches() -> None:
    """An added or removed combinator reports its branches as `path -> row`.

    The combinator is one change on the node, so the branches are the only
    place a reader can see what the new conditions are.
    """
    [change] = diff({"type": "object"}, {"type": "object", "allOf": [{"minProperties": 1}]})
    assert change.old is MISSING
    assert change.new == {"/allOf:0": {"required": False, "minProperties": 1, "branch of": "allOf"}}
    [change] = diff({"oneOf": [{"const": "a"}, {"const": "b"}]}, {"oneOf": [{"const": "a"}]})
    assert (change.path, change.old["const"], change.new) == ("/oneOf:b", "b", MISSING)


def moves(old: dict, new: dict) -> list[tuple]:
    """Run the diff and keep path, keyword, severity and reason."""
    return [(c.path, c.keyword, c.severity, c.reason) for c in diff(old, new)]


STRING, INTEGER = {"type": "string"}, {"type": "integer"}


def test_properties_moved_into_all_of_are_moves() -> None:
    """Properties that went into `allOf` branches are moves, not removals, since the data stays.

    The `allOf` only regroups what the node said, so adding it is compatible.
    """
    old = obj(pet=obj(name=STRING, age=INTEGER))
    new = obj(pet={"type": "object", "allOf": [obj(name=STRING), obj(age=INTEGER)]})
    assert moves(old, new) == [
        ("/pet", "allOf", "compatible", "allOf added"),
        ("/pet/age", None, "compatible", "moved to /pet/allOf:1/age"),
        ("/pet/name", None, "compatible", "moved to /pet/allOf:0/name"),
    ]
    change = diff(old, new)[2]
    assert (change.old, change.new) == (
        {"required": False, **STRING},
        {"required": False, **STRING},
    )


def test_move_out_of_a_branch() -> None:
    """A property taken out of its branch is a move, so the data isn't reported as gone."""
    old = obj(pet={"type": "object", "allOf": [obj(name=STRING)]})
    assert moves(old, obj(pet=obj(name=STRING))) == [
        ("/pet", "allOf", "compatible", "allOf removed"),
        ("/pet/allOf:0/name", None, "compatible", "moved to /pet/name"),
    ]


def test_move_between_branches() -> None:
    """A property moved from one branch to another is one move."""
    old = obj(pet={"allOf": [obj(name=STRING), obj(age=INTEGER)]})
    new = obj(pet={"allOf": [obj(), obj(age=INTEGER, name=STRING)]})
    assert moves(old, new) == [
        ("/pet/allOf:0/name", None, "compatible", "moved to /pet/allOf:1/name"),
    ]


def test_moved_path_takes_the_most_serious_keyword_change() -> None:
    """A moved path takes the most serious change to its row; annotations alone are annotation."""
    old = obj(pet={"type": "object", "allOf": [obj(name=STRING)]})
    assert moves(old, obj(pet=obj(name=INTEGER))) == [
        ("/pet", "allOf", "compatible", "allOf removed"),
        ("/pet/allOf:0/name", None, "breaking", "moved to /pet/name"),
    ]
    titled = obj(pet=obj(name={**STRING, "title": "Name"}))
    assert moves(old, titled)[1] == ("/pet/allOf:0/name", None, "annotation", "moved to /pet/name")


def test_each_path_of_a_subtree_moved_into_a_branch_is_a_move() -> None:
    """Below a move with the same data path each path is matched on its own, and none is lost."""
    old = obj(pet=obj(owner=obj(id=INTEGER)))
    new = obj(pet={"allOf": [obj(owner=obj(id=STRING, extra={}))]})
    assert [change for change in moves(old, new) if change[1] is None] == [
        ("/pet/allOf:0/owner/extra", None, "warning", "optional property added"),
        ("/pet/owner", None, "compatible", "moved to /pet/allOf:0/owner"),
        ("/pet/owner/id", None, "breaking", "moved to /pet/allOf:0/owner/id"),
    ]


def test_ambiguous_moves_are_reported_as_before() -> None:
    """With two places a path could have gone to, nothing is paired and the removal stays."""
    old = obj(pet=obj(name=STRING))
    new = obj(pet={"type": "object", "allOf": [obj(name=STRING), obj(name=STRING)]})
    assert moves(old, new) == [
        ("/pet", "allOf", "breaking", "allOf added"),
        ("/pet/name", None, "breaking", "path removed"),
    ]
    hoisted = obj(a=obj(b=STRING), c=obj(b=STRING), b=STRING)
    assert moves(hoisted, obj(a=obj(), c=obj(), b=STRING))[0][3] == "path removed"


def test_property_named_like_a_branch_has_its_own_data_path() -> None:
    """A property named `allOf:0` is a place in the data, so nothing moves into it."""
    assert moves(obj(name=STRING), obj(**{"allOf:0": obj(name=STRING)})) == [
        ("/allOf:0", None, "warning", "optional property added"),
        ("/name", None, "breaking", "path removed"),
    ]


def test_move_to_another_data_path() -> None:
    """A subtree removed at one place and added unchanged at another is one breaking move."""
    old = obj(a=obj(b=obj(x=STRING), c=INTEGER))
    new = obj(a=obj(c=INTEGER), b=obj(x=STRING))
    assert moves(old, new) == [("/a/b", None, "breaking", "moved to /b")]
    assert moves(new, old) == [("/b", None, "breaking", "moved to /a/b")]
    # A different name or different rows are a removal and an addition.
    assert len(moves(old, obj(a=obj(c=INTEGER), d=obj(x=STRING)))) == 2
    assert len(moves(old, obj(a=obj(c=INTEGER), b=obj(x=INTEGER)))) == 2


def test_branches_of_a_moved_path_are_compared_where_it_moved() -> None:
    """A branch removed from or added to a moved path is judged against the path it moved to."""
    old = obj(pet=obj(name={"oneOf": [STRING, INTEGER]}))
    new = obj(pet={"allOf": [obj(name={"oneOf": [STRING]})]})
    assert [change for change in moves(old, new) if change[0].startswith("/pet/name")] == [
        ("/pet/name", None, "compatible", "moved to /pet/allOf:0/name"),
        ("/pet/name/oneOf:0", None, "compatible", "moved to /pet/allOf:0/name/oneOf:0"),
        ("/pet/name/oneOf:1", None, "breaking", "branch removed"),
    ]
    assert ("/pet/name/oneOf:1", None, "warning", "branch added") in moves(new, old)


def test_all_of_that_adds_a_keyword_is_breaking() -> None:
    """An `allOf` whose branch says something the node didn't is a new condition."""
    old = obj(pet=obj(name=STRING))
    new = obj(
        pet={"type": "object", "allOf": [{**obj(name=STRING), "additionalProperties": False}]}
    )
    assert moves(old, new)[0] == ("/pet", "allOf", "breaking", "allOf added")


def kinds(*values: object, required: bool = True, name: str = "kind") -> list:
    """Build branches that each fix the property `name` to one of `values`."""
    return [
        {**obj(**{name: {"const": value}}), **({"required": [name]} if required else {})}
        for value in values
    ]


def fixed(a: object, b: object, required: list) -> dict:
    """Build an object branch that fixes `a` and `b` and requires the names in `required`."""
    return {**obj(a={"const": a}, b={"const": b}), "required": required}


@pytest.mark.parametrize(
    ("schema", "paths"),
    [
        # A property every branch requires and fixes to a value of its own
        # names them.
        ({"oneOf": kinds("cat", "dog")}, ["cat", "dog"]),
        ({"anyOf": kinds(1, True)}, ["1", "true"]),
        # A single-value `enum` fixes it as well.
        (
            {
                "oneOf": [
                    {**obj(kind={"enum": ["cat"]}), "required": ["kind"]},
                    {**obj(kind={"enum": ["dog"]}), "required": ["kind"]},
                ]
            },
            ["cat", "dog"],
        ),
        # A property some branch doesn't require tells nothing apart.
        ({"oneOf": kinds("cat", "dog", required=False)}, ["0", "1"]),
        # Only the required one qualifies, whatever its name.
        ({"oneOf": [fixed("x", "cat", ["b"]), fixed("y", "dog", ["b"])]}, ["cat", "dog"]),
        # Of two required ones, the alphabetically first.
        ({"oneOf": [fixed("x", "cat", ["b", "a"]), fixed("y", "dog", ["b", "a"])]}, ["x", "y"]),
        # Values that repeat don't tell the branches apart.
        ({"oneOf": [*kinds("cat"), *kinds("cat")]}, ["0", "1"]),
        # The OpenAPI keyword names the property, ahead of the automatic rule,
        # when every branch requires it.
        (
            {
                "discriminator": {"propertyName": "b"},
                "oneOf": [fixed("x", "cat", ["a", "b"]), fixed("y", "dog", ["a", "b"])],
            },
            ["cat", "dog"],
        ),
        (
            {
                "discriminator": {"propertyName": "b"},
                "oneOf": [fixed("x", "cat", ["a"]), fixed("y", "dog", ["a"])],
            },
            ["x", "y"],
        ),
        # `allOf` branches all apply, so they keep the usual labels.
        ({"allOf": kinds("cat", "dog")}, ["0", "1"]),
    ],
)
def test_discriminator_labels(schema: dict, paths: list) -> None:
    """Branches told apart by a property are labelled by its value, so data and path agree."""
    keyword = next(key for key in ("oneOf", "anyOf", "allOf") if key in schema)
    found = [path for path in flatten(schema) if path.count("/") == 1 and ":" in path]
    assert found == [f"/{keyword}:{path}" for path in paths]


def test_discriminator_option() -> None:
    """A named discriminator wins where every branch requires and fixes it."""
    branches = [fixed("x", "cat", ["a", "b"]), fixed("y", "dog", ["a", "b"])]
    schema = obj(p={"oneOf": branches}, q={"oneOf": kinds("cat", "dog")})
    old, new = copy.deepcopy(schema), copy.deepcopy(schema)
    new["properties"]["p"]["oneOf"][0]["properties"]["c"] = {}
    new["properties"]["q"]["oneOf"][0]["properties"]["c"] = {}
    assert [change.path for change in diff(old, new, "b")] == ["/p/oneOf:cat/c", "/q/oneOf:cat/c"]
    assert [change.path for change in diff(old, new)] == ["/p/oneOf:x/c", "/q/oneOf:cat/c"]
