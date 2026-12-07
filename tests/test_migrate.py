"""Tests for migrations.

The helpers run inside other people's applications against stored data, so
they are tested for what they do to awkward documents: incomplete ones,
shared values, values that would be overwritten. The scaffold is tested as
text, because the text is what a person edits and commits.
"""

import subprocess
import sys

import jsonschema
import pytest

from andvari import diff, fingerprint
from andvari.migrate import (
    apply,
    convert,
    drop,
    fill,
    move,
    plan,
    recursive,
    references,
    rename,
    scaffold,
    todo,
    unwrap,
    when,
    when_type,
    wrap,
)


def obj(**properties: object) -> dict:
    """Build an object schema with the given properties, to keep cases short."""
    return {"type": "object", "properties": properties}


def calls(old: dict, new: dict, **options: object) -> list[str]:
    """Return the code lines of the steps in the scaffold, without the comments."""
    text = scaffold(old, new, **options)
    if "STEPS = []" in text:
        return []
    body = text[text.index("STEPS = [") : text.index("\n]")]
    return [line.strip() for line in body.splitlines()[1:] if not line.strip().startswith("#")]


def load(text: str) -> dict:
    """Execute a generated file and return what it defines."""
    namespace: dict = {}
    exec(text, namespace)
    return namespace


@pytest.mark.parametrize(
    ("step", "before", "after"),
    [
        # Each helper on a top-level key, a nested key, and through a list.
        (drop("/a"), {"a": 1, "b": 2}, {"b": 2}),
        (drop("/a/b"), {"a": {"b": 1, "c": 2}}, {"a": {"c": 2}}),
        (drop("/a/*/b"), {"a": [{"b": 1}, {"b": 2, "c": 3}]}, {"a": [{}, {"c": 3}]}),
        (fill("/a", 0), {}, {"a": 0}),
        (fill("/a/b", 0), {"a": {}}, {"a": {"b": 0}}),
        (fill("/a/*/b", 0), {"a": [{}, {"b": 1}]}, {"a": [{"b": 0}, {"b": 1}]}),
        (rename("/a", "z"), {"a": 1}, {"z": 1}),
        (rename("/a/b", "z"), {"a": {"b": 1}}, {"a": {"z": 1}}),
        (rename("/a/*/b", "z"), {"a": [{"b": 1}, {}]}, {"a": [{"z": 1}, {}]}),
        (convert("/a", str), {"a": 1}, {"a": "1"}),
        (convert("/a/b", str), {"a": {"b": 1}}, {"a": {"b": "1"}}),
        (convert("/a/*", str), {"a": [1, 2]}, {"a": ["1", "2"]}),
        (convert("/a/*/b", str), {"a": [{"b": 1}, {}]}, {"a": [{"b": "1"}, {}]}),
        # On an object, `*` is an ordinary key, not every value.
        (drop("/*/a"), {"*": {"a": 1}, "b": {"a": 1}}, {"*": {}, "b": {"a": 1}}),
        # `~` is every value of an object.
        (fill("/m/~/k", 0), {"m": {"a": {}, "b": {"k": 1}}}, {"m": {"a": {"k": 0}, "b": {"k": 1}}}),
        (convert("/m/~", str), {"m": {"a": 1, "b": 2}}, {"m": {"a": "1", "b": "2"}}),
        # A pattern reaches each key it matches anywhere in the key, a
        # declared one included, since the data does not say which is which.
        (
            drop("/~{^x-}/v"),
            {"x-a": {"v": 1}, "ax-": {"v": 2}, "id": {"v": 3}},
            {"x-a": {}, "ax-": {"v": 2}, "id": {"v": 3}},
        ),
        (convert("/~{d}", str), {"id": 1, "x": 2}, {"id": "1", "x": 2}),
        # `\d` is an ASCII digit, as in JSON Schema's ECMA 262 regexes, not
        # any Unicode digit as in Python's default.
        (convert(r"/~{^\d$}", str), {"3": 1, "٣": 2}, {"3": "1", "٣": 2}),
        # `~[n]` is one element of a list, and nothing past its end.
        (rename("/p/~[1]/a", "b"), {"p": [{"a": 1}, {"a": 2}]}, {"p": [{"a": 1}, {"b": 2}]}),
        (convert("/p/~[0]", str), {"p": [1, 2]}, {"p": ["1", 2]}),
        (convert("/p/~[5]", str), {"p": [1, 2]}, {"p": [1, 2]}),
        # Each segment is only for its own kind of value: `~[0]` is not the
        # key `0`, and `~` does not fan out over a list.
        (drop("/~[0]/a"), {"0": {"a": 1}}, {"0": {"a": 1}}),
        (drop("/~/a"), [{"a": 1}], [{"a": 1}]),
    ],
)
def test_helpers(step: object, before: dict, after: dict) -> None:
    """Each helper changes exactly the value its path names, wherever it occurs.

    The paths are the diff's own, so the `*` cases matter most: a field
    inside an array element has to be reached in every element.
    """
    assert apply([step], before) == after


@pytest.mark.parametrize(
    "step",
    [
        drop("/a/b"),
        fill("/a/b", 0),
        rename("/a/b", "z"),
        convert("/a/b", str),
        convert("/a/*/b", str),
    ],
)
@pytest.mark.parametrize("document", [{}, {"a": None}, {"a": "text"}, {"a": [1]}, []])
def test_helpers_skip_data_without_the_path(step: object, document: object) -> None:
    """Where the data lacks the path or has another shape, nothing happens.

    Stored documents written under older rules are often incomplete. A
    migration that crashed on the first one missing an optional field could
    not be run at all.
    """
    assert apply([step], document) == document


def test_fill_never_overwrites() -> None:
    """A value already there is kept, even null.

    The data may hold a deliberate value that the new default would destroy.
    """
    assert apply([fill("/a", 0)], {"a": None}) == {"a": None}


def test_rename_refuses_to_overwrite() -> None:
    """Renaming onto a key that is set raises, naming the path.

    Keeping either value would silently lose the other one.
    """
    with pytest.raises(ValueError, match="/a"):
        apply([rename("/a", "b")], {"a": 1, "b": 2})


def test_apply_copies() -> None:
    """The input document is never changed, and filled values are not shared.

    A caller may keep the original to compare or to retry. And if two
    documents got one shared default object, editing one would edit both.
    """
    document = {"a": 1, "items": [{}, {}]}
    migrated = apply([drop("/a"), fill("/items/*/tags", [])], document)
    assert document == {"a": 1, "items": [{}, {}]}
    first, second = migrated["items"]
    first["tags"].append("x")
    assert second["tags"] == []


def test_todo_raises_naming_the_path() -> None:
    """An unmade decision stops the migration instead of passing data through.

    Running a migration with a `todo` left in it would store documents that
    were never moved to the new schema.
    """
    with pytest.raises(NotImplementedError, match="^/note: maxLength changed$"):
        apply([todo("/note", "maxLength changed")], {"note": "x"})


@pytest.mark.parametrize(
    "create",
    [
        lambda: drop("/"),
        lambda: fill("/", {}),
        lambda: rename("/", "a"),
        lambda: convert("/", str),
        lambda: drop("/a/*"),
        lambda: fill("/a/*", 0),
        lambda: rename("/a/*", "b"),
        lambda: drop("/m/~"),
        lambda: fill("/m/~{x}", 0),
        lambda: rename("/m/~[0]", "b"),
        lambda: drop("/~[x]/a"),
        lambda: drop("a"),
        lambda: recursive("a", []),
        lambda: recursive("/", ["/"]),
    ],
)
def test_invalid_targets_raise_when_created(create: object) -> None:
    """A path that cannot be a target fails when the step is made.

    Steps are made when the migration file is imported. Failing there means
    a wrong path is found before any document has been touched.
    """
    with pytest.raises(ValueError):
        create()


def test_escaped_names_reach_the_data() -> None:
    """A property name with `/` or `~` in it is found by the escaped diff path.

    The diff writes the name `a/b~c` as `/a~1b~0c`. If the helpers did not
    undo that, the step would look for the wrong key and quietly do nothing.
    """
    old, new = obj(**{"a/b~c": {}, "~1": {}}), obj()
    assert calls(old, new) == ["drop('/a~1b~0c'),", "drop('/~01'),"]
    migrate = load(scaffold(old, new))["migrate"]
    assert migrate({"a/b~c": 1, "~1": 2, "/": 3}) == {"/": 3}


OLD = {"type": "object", "properties": {"gone": {"type": "string"}, "note": {"maxLength": 200}}}
NEW = {
    "type": "object",
    "title": "T",
    "required": ["owner"],
    "properties": {"note": {"maxLength": 100}, "owner": {"default": {"name": "x", "id": 0}}},
}


# A tree: each node has a name, a field that is going away, and child nodes
# of the same kind, through a reference to the whole schema.
TREE = obj(name={"type": "string"}, legacy={"type": "string"})
TREE["properties"]["children"] = {"type": "array", "items": {"$ref": "#"}}
TREE_NEW = {**TREE, "properties": {k: v for k, v in TREE["properties"].items() if k != "legacy"}}


def test_scaffold_text() -> None:
    """The whole generated file, compared exactly.

    The file is the product: a person reads it, edits it and commits it. The
    case has one step of each kind, a default whose keys come out sorted, and
    a title change that gets no step.
    """
    expected = f'''\
# generated by andvari from two versions of a JSON Schema
#
# Replace each todo() with drop, fill, rename, move, wrap, unwrap, convert or recursive,
# then commit it.
# A todo() raises when the migration runs.

from andvari.migrate import apply, drop, fill, todo

OLD_FINGERPRINT = '{fingerprint(OLD)}'
NEW_FINGERPRINT = '{fingerprint(NEW)}'

STEPS = [
    # breaking  /gone  -  path removed
    # old {{"required":false,"type":"string"}}
    drop('/gone'),
    # breaking  /note  maxLength  maxLength changed
    # old 200
    # new 100
    todo('/note', 'maxLength changed'),
    # breaking  /owner  -  required property added
    # new {{"default":{{"id":0,"name":"x"}},"required":true}}
    fill('/owner', {{'id': 0, 'name': 'x'}}),
]


def migrate(document: dict) -> dict:
    """Return a copy of `document` moved from schema OLD_FINGERPRINT to NEW_FINGERPRINT."""
    return apply(STEPS, document)
'''
    assert scaffold(OLD, NEW) == expected


def reordered(value: object) -> object:
    """Return `value` with the keys of every object in reverse order."""
    if isinstance(value, dict):
        return {key: reordered(value[key]) for key in reversed(value)}
    if isinstance(value, list):
        return [reordered(item) for item in value]
    return value


def test_scaffold_ignores_key_order() -> None:
    """Reordered input gives the same file, byte for byte.

    A third party re-saving its schema with keys in another order has changed
    nothing, and a regenerated file must not show a difference in review.
    """
    assert scaffold(reordered(OLD), reordered(NEW)) == scaffold(OLD, NEW)


def test_scaffold_identity() -> None:
    """Two equal schemas give an empty migration that runs.

    An identity migration is valid, and the file must still lint without
    unused imports.
    """
    text = scaffold(OLD, OLD)
    assert "STEPS = []\n" in text
    assert "from andvari.migrate import apply\n" in text
    assert load(text)["migrate"]({"a": 1}) == {"a": 1}


def test_generated_file_runs() -> None:
    """The generated text is Python that does the migration it describes.

    Without a `todo` it moves a sample document. With one it refuses, so an
    unfinished migration cannot run by accident.
    """
    old = obj(gone={}, owner={})
    new = {**obj(owner={"default": "nobody"}), "required": ["owner"]}
    migrate = load(scaffold(old, new))["migrate"]
    assert migrate({"gone": 1}) == {"owner": "nobody"}
    assert migrate({"gone": 1, "owner": "a"}) == {"owner": "a"}
    with pytest.raises(NotImplementedError):
        load(scaffold(OLD, NEW))["migrate"]({})


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (OLD, NEW),
        (obj(**{"a/b": {}}), NEW),
        (obj(x={"items": {}}), NEW),
        (TREE, TREE_NEW),
        (
            obj(a=obj(b={}), c={"type": "string"}),
            obj(a=obj(), b={}, c={"type": "array", "items": {"type": "string"}}),
        ),
    ],
)
def test_generated_file_passes_lint(old: dict, new: dict) -> None:
    """The file passes this repository's lint rules, apart from line length.

    People commit it into their own code. Comments hold canonical values that
    can be any length, so only line length is exempt.
    """
    done = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--ignore", "E501", "--stdin-filename", "m.py"],
        input=scaffold(old, new),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        # A required property gets its default where the schema gives one,
        # whether the property is new or only became required.
        (obj(), {**obj(a={"default": 1}), "required": ["a"]}, ["fill('/a', 1),"]),
        (obj(a={"default": 1}), {**obj(a={"default": 1}), "required": ["a"]}, ["fill('/a', 1),"]),
        (obj(), {**obj(a={}), "required": ["a"]}, ["todo('/a', 'required property added'),"]),
        # A `oneOf` branch told apart by its type gets its steps relative to
        # the node, run only on nodes of that type.
        (
            obj(p={"oneOf": [obj(a={}, b={})]}),
            obj(p={"oneOf": [obj(a={})]}),
            ["when_type(", "'/p',", "'object',", "drop('/b'),", "),"],
        ),
        # Every `allOf` branch applies to the data, so its step acts at the
        # data path.
        (
            {"allOf": [obj()]},
            {"allOf": [{**obj(a={"default": 1}), "required": ["a"]}]},
            ["fill('/a', 1),"],
        ),
        # `*` is every element, not one value to drop.
        (obj(x={"items": {}}), obj(x={}), ["todo('/x/*', 'path removed'),"]),
        # The root cannot be replaced by a step.
        ({"type": "string"}, {"type": "integer"}, ["todo('/', 'type changed'),"]),
        # A property merely named like a branch is a property.
        (obj(**{"oneOf:x": {}}), obj(), ["drop('/oneOf:x'),"]),
        # Dropping every value of a map or a pattern, or one element of a
        # tuple, which would shift the rest, is a decision.
        (obj(m={"additionalProperties": {}}), obj(m={}), ["todo('/m/~', 'path removed'),"]),
        ({"patternProperties": {"^x": {}}}, {}, ["todo('/~{^x}', 'path removed'),"]),
        ({"prefixItems": [{}, {}]}, {"prefixItems": [{}]}, ["todo('/~[1]', 'path removed'),"]),
        # In a pure map `~` reaches exactly the values it describes. Beside
        # declared properties or patterns it would reach those too.
        ({"additionalProperties": obj(a={})}, {"additionalProperties": obj()}, ["drop('/~/a'),"]),
        (
            {**obj(id={}), "additionalProperties": obj(a={})},
            {**obj(id={}), "additionalProperties": obj()},
            ["todo('/~/a', 'path removed'),"],
        ),
        (
            {"patternProperties": {"^x": {}}, "additionalProperties": obj(a={})},
            {"patternProperties": {"^x": {}}, "additionalProperties": obj()},
            ["todo('/~/a', 'path removed'),"],
        ),
        # Beside `prefixItems`, `*` reaches the prefix as well, which the item
        # schema does not describe.
        (
            {"prefixItems": [{}], "items": obj(a={})},
            {"prefixItems": [{}], "items": obj()},
            ["todo('/*/a', 'path removed'),"],
        ),
        # An object that became a list of such objects: its removed field is
        # not at `/a/b` any more, so dropping it there would do nothing.
        (
            obj(a=obj(b={})),
            obj(a={"type": "array", "items": obj()}),
            [
                "todo('/a', 'type changed'),",
                "todo('/a/*', 'items added'),",
                "todo('/a/b', 'path removed'),",
            ],
        ),
    ],
)
def test_change_to_step(old: dict, new: dict, expected: list) -> None:
    """Each breaking change becomes the step that is safe for it.

    Only what is certain is done mechanically. Anything the path cannot
    address in data is left to a person.
    """
    assert calls(old, new) == expected


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ({}, {"title": "A"}),
        ({"type": "integer"}, {"type": "number"}),
        ({"enum": [1]}, {"enum": [1, 2]}),
        (obj(), obj(a={})),
    ],
)
def test_no_step_for_harmless_changes(old: dict, new: dict) -> None:
    """Annotation, compatible and warning changes get no step.

    Data that was valid under the old schema is still valid, so there is
    nothing to move. A step here would only be noise to delete by hand.
    """
    assert "STEPS = []\n" in scaffold(old, new)


def test_a_line_break_in_a_property_name_cannot_add_code() -> None:
    """The schema is written by someone else, and its names end up in a file that gets run.

    A property name with a line break in it would end the comment it is
    quoted in, and whatever follows would be read as code. The generated file
    must hold the name on one line, and running it must do nothing but define
    the migration.
    """
    name = "x\nraise SystemExit('injected')\n#"
    text = scaffold({"properties": {name: {"type": "string"}}}, {"properties": {}})
    assert "\nraise" not in text
    scope: dict = {}
    exec(text, scope)
    assert scope["migrate"]({name: "v", "kept": 1}) == {"kept": 1}


@pytest.mark.parametrize(
    ("step", "before", "after"),
    [
        # Four levels, reached through a list at one level and through a
        # plain property at the next.
        (
            recursive("/", ["/children/*", "/next"], drop("/x")),
            {"x": 1, "k": 1, "children": [{"x": 2, "next": {"x": 3, "children": [{"x": 4}]}}]},
            {"k": 1, "children": [{"next": {"children": [{}]}}]},
        ),
        # Two loops out of every node, as in a binary tree.
        (
            recursive("/", ["/left", "/right"], fill("/n", 0)),
            {"left": {"left": {}, "right": {"n": 5}}, "right": {}},
            {"n": 0, "left": {"n": 0, "left": {"n": 0}, "right": {"n": 5}}, "right": {"n": 0}},
        ),
        # Starting below the document, through a list, with several steps
        # per node. The top of the document is not a node and is left alone.
        (
            recursive("/tree/*", ["/kids/*"], rename("/a", "b"), drop("/c")),
            {"a": 1, "c": 1, "tree": [{"a": 1, "c": 2, "kids": [{"a": 2, "kids": "none"}]}]},
            {"a": 1, "c": 1, "tree": [{"b": 1, "kids": [{"b": 2, "kids": "none"}]}]},
        ),
    ],
)
def test_recursive(step: object, before: dict, after: dict) -> None:
    """The steps reach every level, by every loop, and nothing outside the nodes.

    A tree is stored as nested nodes of one kind. A step that only reached the
    top node would leave every nested one on the old schema without a word.
    Data in an unexpected shape on the way ends that branch quietly, like it
    does for every other step.
    """
    assert apply([step], before) == after


def test_recursive_is_not_limited_by_depth() -> None:
    """A document nested far deeper than Python's recursion limit is migrated.

    Real trees can be deep, and a migration that crashed on the deepest
    stored document would stop the whole run. `apply` is not used here,
    because its copy of the document is itself limited by depth.
    """
    depth = 5000
    document: dict = {"x": 0}
    node = document
    for level in range(1, depth):
        node["next"] = {"x": level}
        node = node["next"]
    recursive("/", ["/next"], drop("/x"))(document)
    node, seen = document, 0
    while node is not None:
        assert "x" not in node
        node, seen = node.get("next"), seen + 1
    assert seen == depth


def test_tree_scaffold() -> None:
    """A field removed from a tree node is dropped from every node, not only the top.

    The first-level step covers the top node. The recursive step carries the
    same step to the children, their children and so on. The file is
    compared exactly, then run on a three-level tree.
    """
    expected = f'''\
# generated by andvari from two versions of a JSON Schema
#
# Replace each todo() with drop, fill, rename, move, wrap, unwrap, convert or recursive,
# then commit it.
# A todo() raises when the migration runs.

from andvari.migrate import apply, drop, recursive

OLD_FINGERPRINT = '{fingerprint(TREE)}'
NEW_FINGERPRINT = '{fingerprint(TREE_NEW)}'

STEPS = [
    # breaking  /legacy  -  path removed
    # old {{"required":false,"type":"string"}}
    drop('/legacy'),
    # recursive  /children/*  repeats at every level
    recursive(
        '/children/*',
        ['/children/*'],
        # breaking  /legacy  -  path removed
        # old {{"required":false,"type":"string"}}
        drop('/legacy'),
    ),
]


def migrate(document: dict) -> dict:
    """Return a copy of `document` moved from schema OLD_FINGERPRINT to NEW_FINGERPRINT."""
    return apply(STEPS, document)
'''
    text = scaffold(TREE, TREE_NEW)
    assert text == expected
    document = {
        "name": "a",
        "legacy": 1,
        "children": [{"name": "b", "legacy": 2, "children": [{"name": "c", "legacy": 3}]}],
    }
    assert load(text)["migrate"](document) == {
        "name": "a",
        "children": [{"name": "b", "children": [{"name": "c"}]}],
    }


def tree(node: dict, **extra: object) -> dict:
    """Build a schema whose property `tree` is the definition `node`, which has `kids` of itself."""
    node = {
        **node,
        "properties": {**node["properties"], "kids": {"items": {"$ref": "#/$defs/node"}}},
    }
    return {**obj(tree={"$ref": "#/$defs/node"}, **extra), "$defs": {"node": node}}


def test_recursive_definition_at_a_property() -> None:
    """A definition that contains itself is migrated at every level where it is used.

    Here the definition sits under `$defs` and is used at a property, not at
    the root, and gains a required property with a default. Each nested node
    has to get the default, or the nested ones would fail the new schema.
    """
    old = tree(obj(name={}))
    new = tree({**obj(name={}, label={"default": "none"}), "required": ["label"]})
    assert calls(old, new) == [
        "fill('/tree/label', 'none'),",
        "recursive(",
        "'/tree/kids/*',",
        "['/kids/*'],",
        "fill('/label', 'none'),",
        "),",
    ]
    document = {"tree": {"name": "a", "kids": [{"kids": [{"label": "set"}]}]}}
    assert load(scaffold(old, new))["migrate"](document) == {
        "tree": {
            "name": "a",
            "label": "none",
            "kids": [{"label": "none", "kids": [{"label": "set"}]}],
        }
    }


def test_no_recursive_step_without_a_breaking_change_inside() -> None:
    """A recursive definition that did not break gets no step, wherever it is used.

    An empty repetition would only be noise in a file someone has to read.
    """
    old = tree(obj(name={}), gone={})
    new = tree(obj(name={}, extra={}))
    assert calls(old, new) == ["drop('/gone'),"]


UNTANGLED = "todo({!r}, 'recursive: repeat the steps at every level'),"


def meta(schema: dict) -> dict:
    """Add a definition `meta` that contains itself, for the nodes of `tree` to hold."""
    return {**schema, "$defs": {**schema["$defs"], "meta": obj(up={"$ref": "#/$defs/meta"})}}


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        # The place where the schema refers back is inside a branch, which
        # `recursive` doesn't follow. The first level is dispatched by type.
        (
            {
                **obj(t={"oneOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}),
                "$defs": {"node": obj(legacy={}, kids={"items": {"$ref": "#/$defs/node"}})},
            },
            {
                **obj(t={"oneOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]}),
                "$defs": {"node": obj(kids={"items": {"$ref": "#/$defs/node"}})},
            },
            [
                "when_type(",
                "'/t',",
                "'object',",
                "drop('/legacy'),",
                "),",
                UNTANGLED.format("/t/oneOf:0/kids/*"),
            ],
        ),
        # One of the two ways down from a node goes through a branch. The
        # place reached through `kids` is not in a branch itself, but the
        # repetition from it would have to pass through one.
        (
            tree(obj(legacy={}, next={"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]})),
            tree(obj(next={"anyOf": [{"$ref": "#/$defs/node"}, {"type": "null"}]})),
            [
                "drop('/tree/legacy'),",
                UNTANGLED.format("/tree/kids/*"),
                UNTANGLED.format("/tree/next/anyOf:0"),
            ],
        ),
        # The definition contains itself at a different place in each
        # version, so no way down is the same in both.
        (
            {
                **obj(p={"$ref": "#/$defs/x"}),
                "$defs": {"x": obj(legacy={}, a={"$ref": "#/$defs/x"})},
            },
            {"$ref": "#/$defs/x", "$defs": {"x": obj(p=obj(a={"$ref": "#/$defs/x"}))}},
            ["drop('/p/legacy'),", UNTANGLED.format("/p/a")],
        ),
        # The node refers back through `~` beside declared properties, so the
        # nested levels cannot be told apart from the declared values.
        (
            {**obj(name={}, legacy={}), "additionalProperties": {"$ref": "#"}},
            {**obj(name={}), "additionalProperties": {"$ref": "#"}},
            ["drop('/legacy'),", UNTANGLED.format("/~")],
        ),
        # Each node holds a second structure that contains itself. Its levels
        # would need a repetition inside the repetition.
        (
            meta(tree(obj(legacy={}, meta={"$ref": "#/$defs/meta"}))),
            meta(tree(obj(meta={"$ref": "#/$defs/meta"}))),
            ["drop('/tree/legacy'),", UNTANGLED.format("/tree/kids/*")],
        ),
    ],
)
def test_recursion_left_to_a_person(old: dict, new: dict, expected: list) -> None:
    """When the repetition cannot be written mechanically, it is one `todo`.

    Repeating the steps by a wrong or partial route would leave some levels
    unmigrated while the file looked finished. A `todo` stops the migration
    until a person has written the repetition.
    """
    assert calls(old, new) == expected


def test_type_change_inside_a_recursive_definition() -> None:
    """The rule for a field whose type changed holds at every level too.

    The definition's own changes get the same steps as the first level, so a
    removed field under an object that became a list is a `todo` there as well.
    """
    old = tree(obj(meta=obj(b={})))
    new = tree(obj(meta={"type": "array", "items": obj()}))
    steps = calls(old, new)
    assert steps[steps.index("recursive(") :] == [
        "recursive(",
        "'/tree/kids/*',",
        "['/kids/*'],",
        "todo('/meta', 'type changed'),",
        "todo('/meta/*', 'items added'),",
        "todo('/meta/b', 'path removed'),",
        "),",
    ]


def mutual(*extra: str) -> dict:
    """Build two definitions that each contain themselves and each other."""
    a = obj(b={"$ref": "#/$defs/b"}, self={"$ref": "#/$defs/a"}, **{name: {} for name in extra})
    b = obj(a={"$ref": "#/$defs/a"}, self={"$ref": "#/$defs/b"})
    return {**obj(x={"$ref": "#/$defs/a"}), "$defs": {"a": a, "b": b}}


def test_mutually_recursive_definitions() -> None:
    """Definitions that refer to each other end in a finite, fixed file.

    The definitions stay a `$ref` and are compared once each, so the place
    that enters the cycle gets one `todo` and the definitions' own rows get
    no step. The result does not depend on key order.
    """
    old, new = mutual("gone"), mutual()
    assert calls(old, new) == [TANGLED.format("/x", "#/$defs/a")]
    assert scaffold(reordered(old), reordered(new)) == scaffold(old, new)


TANGLED = "todo({!r}, 'mutually recursive: {}: repeat the steps at every level'),"


def test_cycle_without_a_breaking_change_gets_no_step() -> None:
    """A cycle of definitions that only gained an optional field needs nothing done.

    An empty `todo` would stop a migration that has nothing to do.
    """
    old, new = mutual(), mutual()
    new["$defs"]["b"]["properties"]["note"] = {}
    assert diff(old, new)
    assert plan(old, new) == []


def test_each_place_entering_a_cycle_gets_one_todo() -> None:
    """Two places that use the cycle each get one `todo`, and no step names a `#` path.

    The `#` rows are definitions, not places in a document, so a step there
    could never find anything.
    """
    old, new = mutual("gone"), mutual()
    for schema in (old, new):
        schema["properties"]["y"] = {"$ref": "#/$defs/b"}
    steps = plan(old, new)
    assert all("'#" not in line for _, lines, _ in steps for line in lines)
    assert calls(old, new) == [
        TANGLED.format("/x", "#/$defs/a"),
        TANGLED.format("/y", "#/$defs/b"),
    ]


def test_reference_under_a_property_named_default_is_found() -> None:
    """A `$ref` under a property called `default` is a reference, not data.

    Only the value of the keyword `default` is data. Skipping the property
    would leave a recursion through it unmigrated without a word.
    """
    assert references({"properties": {"default": {"$ref": "#"}}}) == ["#"]
    assert references({"default": {"$ref": "#"}}) == []


def test_a_line_break_in_a_name_cannot_add_code_to_a_recursive_step() -> None:
    """Names from the schema stay inside comments and strings in a recursive step too.

    The name of the removed field lands in a comment indented inside the
    step, and the name of the way down lands in the step's own comment.
    """
    name = "x\nraise SystemExit('injected')\n#"
    old = {"properties": {name: {}, f"{name}k": {"items": {"$ref": "#"}}}}
    new = {"properties": {f"{name}k": {"items": {"$ref": "#"}}}}
    text = scaffold(old, new)
    assert "\nraise" not in text
    migrate = load(text)["migrate"]
    document = {name: 1, f"{name}k": [{name: 2, f"{name}k": [{name: 3}]}]}
    assert migrate(document) == {f"{name}k": [{f"{name}k": [{}]}]}


def test_recursion_through_a_keyword_that_is_not_followed_is_not_silent() -> None:
    """A schema can contain itself through the list form of `items` and similar keywords.

    Those are compared as whole values, so no step can reach the nested
    levels. Leaving them unmigrated without a word is the worst outcome a
    migration can have, so the place gets a step that raises. With nothing
    breaking in the definition there is nothing to repeat and no step.
    """

    def node(extra: dict) -> dict:
        return {"properties": {"name": {}, **extra}, "items": [{"$ref": "#"}]}

    steps = plan(node({"legacy": {"type": "string"}}), node({}))
    assert [helper for helper, _, _ in steps] == ["drop", "todo"]
    assert steps[1][1] == [
        "# recursive  /  through items",
        "todo('/', 'recursive through items: repeat the steps at every level'),",
    ]
    assert plan(node({}), node({"note": {"type": "string"}})) == []


def test_pure_map_migration() -> None:
    """Steps inside a map's values reach every value, and the file runs.

    A map of named entries is a common shape. With only
    `additionalProperties` on it, `~` reaches exactly the entries, so a
    removed field and a required one with a default get real steps.
    """
    old = obj(meta={"type": "object", "additionalProperties": obj(kind={}, legacy={})})
    entry = {**obj(kind={"default": "x"}), "required": ["kind"]}
    new = obj(meta={"type": "object", "additionalProperties": entry})
    assert calls(old, new) == ["fill('/meta/~/kind', 'x'),", "drop('/meta/~/legacy'),"]
    migrate = load(scaffold(old, new))["migrate"]
    document = {"meta": {"a": {"legacy": 1}, "b": {"kind": "y"}}}
    assert migrate(document) == {"meta": {"a": {"kind": "x"}, "b": {"kind": "y"}}}


def test_recursion_through_a_map() -> None:
    """A tree whose children sit in a map is migrated at every level.

    The schema refers back from inside `additionalProperties`, which is
    followed, so the repetition is a `recursive` step through `~`.
    """

    def node(**extra: object) -> dict:
        children = {"type": "object", "additionalProperties": {"$ref": "#"}}
        return obj(name={}, children=children, **extra)

    old, new = node(legacy={}), node()
    assert calls(old, new) == [
        "drop('/legacy'),",
        "recursive(",
        "'/children/~',",
        "['/children/~'],",
        "drop('/legacy'),",
        "),",
    ]
    document = {
        "legacy": 1,
        "children": {"a": {"legacy": 2, "children": {"b": {"legacy": 3, "name": "c"}}}},
    }
    assert load(scaffold(old, new))["migrate"](document) == {
        "children": {"a": {"children": {"b": {"name": "c"}}}}
    }


def test_validating_file_checks_the_migrated_copy() -> None:
    """With `validate`, a migrated document that breaks the new schema raises.

    The check is what the flag is for: valid results come back, and an
    invalid one cannot be stored by mistake. The input stays untouched.
    """
    old = obj(gone={}, owner={"type": "string"})
    new = {**obj(owner={"type": "string", "default": "nobody"}), "required": ["owner"]}
    migrate = load(scaffold(old, new, validate=True))["migrate"]
    document = {"gone": 1}
    assert migrate(document) == {"owner": "nobody"}
    assert document == {"gone": 1}
    with pytest.raises(jsonschema.ValidationError):
        migrate({"owner": 5})


def test_validating_file_reads_patterns_the_ecma_way() -> None:
    """In the check, `\\w` is ASCII as in JSON Schema, so `blåbær` fails `^\\w+$`.

    Python's default would accept it, and the check would pass a document
    the publisher's own validator rejects. Keys under a pattern and the
    data in `enum` are covered too, and `enum` values are left as written.
    """
    new = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "pattern": "^\\w+$"},
            "tag": {"enum": ["(?a)x"]},
        },
        "patternProperties": {"^\\w+_x$": {"type": "integer"}},
    }
    migrate = load(scaffold({**new, "title": "old"}, new, validate=True))["migrate"]
    assert migrate({"name": "blabar", "tag": "(?a)x", "ab_x": 1}) == {
        "name": "blabar",
        "tag": "(?a)x",
        "ab_x": 1,
    }
    assert migrate({"blåbær_x": "not checked"})["blåbær_x"] == "not checked"
    with pytest.raises(jsonschema.ValidationError):
        migrate({"name": "blåbær"})


def test_validating_file_refuses_an_edited_schema() -> None:
    """Editing the embedded schema makes the file fail when it is loaded.

    The schema has to stay the one NEW_FINGERPRINT names, or the check would
    pass documents against a schema nobody published.
    """
    text = scaffold(OLD, NEW, validate=True)
    edited = text.replace('"maxLength": 100', '"maxLength": 101')
    assert edited != text
    with pytest.raises(ValueError, match="fingerprint"):
        load(edited)


def test_validating_file_without_jsonschema(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without jsonschema the file fails when loaded and says what to install."""
    monkeypatch.setitem(sys.modules, "jsonschema", None)
    with pytest.raises(ImportError, match=r"andvari\[validate\]"):
        load(scaffold(OLD, NEW, validate=True))


def test_validating_file_cannot_be_broken_into_by_the_schema() -> None:
    """Text in the schema stays data and comes back exactly.

    Triple quotes, quotes, backslashes and a line break could end a string
    literal and add code if the schema were pasted into the file as it is.
    """
    nasty = "'''\"\"\" \\ \n x = 1 # ''' \\'"
    new = {"description": nasty, "properties": {nasty: {"const": nasty}}}
    namespace = load(scaffold({}, new, validate=True))
    assert namespace["NEW_SCHEMA"] == new
    assert fingerprint(namespace["NEW_SCHEMA"]) == namespace["NEW_FINGERPRINT"]
    assert "x" not in namespace


def test_validating_file_ignores_key_order() -> None:
    """The embedded schema is written the same whatever the input's key order."""
    text = scaffold(OLD, NEW, validate=True)
    assert scaffold(reordered(OLD), reordered(NEW), validate=True) == text
    assert scaffold(OLD, NEW, validate=True) == text


def test_validating_file_passes_lint() -> None:
    """The validating file passes the same lint rules as the plain one."""
    done = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--ignore", "E501", "--stdin-filename", "m.py"],
        input=scaffold(OLD, NEW, validate=True),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout


PET = obj(pet=obj(name={"type": "string"}, age={"type": "integer"}))
PET_SPLIT = obj(
    pet={
        "type": "object",
        "allOf": [obj(name={"type": "string"}), obj(age={"type": "integer"})],
    }
)


def test_properties_moved_into_all_of_are_not_dropped() -> None:
    """Data the new schema still describes inside a branch is never dropped.

    The `allOf` only regroups what the node said, so it needs no step either.
    """
    assert calls(PET, PET_SPLIT) == []
    assert [(change.severity, change.reason) for change in diff(PET, PET_SPLIT)] == [
        ("compatible", "allOf added"),
        ("compatible", "moved to /pet/allOf:1/age"),
        ("compatible", "moved to /pet/allOf:0/name"),
    ]


S, N = {"type": "string"}, {"type": "integer"}


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        # Out of a branch, the data stays where it is.
        (obj(pet={"type": "object", "allOf": [obj(name=S)]}), obj(pet=obj(name=S)), []),
        # Between branches as well.
        (
            obj(pet={"allOf": [obj(name=S), obj(age=N)]}),
            obj(pet={"allOf": [obj(), obj(age=N, name=S)]}),
            [],
        ),
        # A moved field whose type changed gets the step for that at its new path.
        (
            obj(pet={"type": "object", "allOf": [obj(name=S)]}),
            obj(pet=obj(name=N)),
            ["todo('/pet/name', 'type changed'),"],
        ),
        # Two branches could hold the data: no pairing, and no drop either.
        (
            PET,
            obj(pet={"type": "object", "allOf": [obj(name=S, age=N), obj(name=S, age=N)]}),
            [
                "todo('/pet', 'allOf added'),",
                "todo('/pet/age', 'path removed'),",
                "todo('/pet/name', 'path removed'),",
            ],
        ),
        # A property named `allOf:0` is a place in the data, so `/name` is gone.
        (obj(name=S), obj(**{"allOf:0": obj(name=S)}), ["drop('/name'),"]),
        # Object to a list of the same object and back.
        (obj(a=obj(b=S)), obj(a={"type": "array", "items": obj(b=S)}), ["wrap('/a'),"]),
        (obj(a={"type": "array", "items": obj(b=S)}), obj(a=obj(b=S)), ["unwrap('/a'),"]),
        (obj(a=S), obj(a={"type": "array", "items": S}), ["wrap('/a'),"]),
        # Items that differ from the old value are not only a wrapping.
        (
            obj(a=obj(b=S)),
            obj(a={"type": "array", "items": obj(b=N)}),
            [
                "todo('/a', 'type changed'),",
                "todo('/a/*', 'items added'),",
                "todo('/a/b', 'path removed'),",
            ],
        ),
        # A property moved up or down a level.
        (obj(a=obj(b=S, c=N)), obj(a=obj(c=N), b=S), ["move('/a/b', '/b'),"]),
        (obj(a=obj(c=N), b=S), obj(a=obj(b=S, c=N)), ["move('/b', '/a/b'),"]),
        (
            obj(rows={"type": "array", "items": obj(a=obj(b=S))}),
            obj(rows={"type": "array", "items": obj(a=obj(), b=S)}),
            ["move('/rows/*/a/b', '/rows/*/b'),"],
        ),
        # Out of every element of a list is not one place to move to.
        (
            obj(rows={"type": "array", "items": obj(b=S)}),
            obj(rows={"type": "array", "items": obj()}, b=S),
            ["todo('/rows/*/b', 'moved to /b'),"],
        ),
        # Required under an optional parent, the value may be absent, and
        # where it is required now it gets the default.
        (
            obj(a={**obj(b={**S, "default": "x"}), "required": ["b"]}),
            {**obj(a=obj(), b={**S, "default": "x"}), "required": ["b"]},
            ["move('/a/b', '/b'),", "fill('/b', 'x'),"],
        ),
    ],
)
def test_moves_and_wrapping_to_steps(old: dict, new: dict, expected: list) -> None:
    """Moved data gets a step that moves it, never one that drops it."""
    assert calls(old, new) == expected


@pytest.mark.parametrize(
    ("step", "before", "after"),
    [
        (move("/a/b", "/b"), {"a": {"b": 1, "c": 2}}, {"a": {"c": 2}, "b": 1}),
        (move("/b", "/a/b"), {"a": {}, "b": 1}, {"a": {"b": 1}}),
        (
            move("/rows/*/a/b", "/rows/*/b"),
            {"rows": [{"a": {"b": 1}}, {"a": {}}, {"a": {"b": 2}}]},
            {"rows": [{"a": {}, "b": 1}, {"a": {}}, {"a": {}, "b": 2}]},
        ),
        (
            move("/m/~/a", "/m/~/b/a"),
            {"m": {"x": {"a": 1, "b": {}}}},
            {"m": {"x": {"b": {"a": 1}}}},
        ),
        # Where the parent of `to` is missing or not an object, the value stays.
        (move("/b", "/a/b"), {"b": 1}, {"b": 1}),
        (move("/b", "/a/b"), {"a": [], "b": 1}, {"a": [], "b": 1}),
        (move("/a/b", "/b"), {"a": 1}, {"a": 1}),
        (wrap("/a"), {"a": {"b": 1}}, {"a": [{"b": 1}]}),
        (wrap("/*/a"), [{"a": 1}, {}], [{"a": [1]}, {}]),
        (wrap("/a"), {}, {}),
        (wrap("/a/b"), {"a": 1}, {"a": 1}),
        (unwrap("/a"), {"a": [{"b": 1}]}, {"a": {"b": 1}}),
        (unwrap("/a"), {"a": {"b": 1}}, {"a": {"b": 1}}),
        (unwrap("/a"), {}, {}),
        (unwrap("/a/b"), {"a": 1}, {"a": 1}),
    ],
)
def test_move_wrap_unwrap(step: object, before: object, after: object) -> None:
    """Each moves, wraps or unwraps the value its path names, and skips data without it."""
    assert apply([step], before) == after


def test_move_refuses_to_overwrite() -> None:
    """Moving onto a key that is set raises, naming the path, as `rename` does."""
    with pytest.raises(ValueError, match="/a/b"):
        apply([move("/a/b", "/b")], {"a": {"b": 1}, "b": 2})


def test_unwrap_refuses_lists_of_other_lengths() -> None:
    """A list of two or none can't become one value without losing or inventing data."""
    with pytest.raises(ValueError, match="^/a: cannot unwrap a list of 2 elements$"):
        apply([unwrap("/a")], {"a": [1, 2]})
    with pytest.raises(ValueError, match="/a"):
        apply([unwrap("/a")], {"a": []})


@pytest.mark.parametrize(
    "create",
    [
        lambda: move("/", "/a"),
        lambda: move("/a", "/b/*"),
        lambda: move("/a/*/b", "/b"),
        lambda: move("/a/*/b", "/c/*/b"),
        lambda: move("/a", "/b/*/a"),
        lambda: move("/m/~/a", "/n/~/a"),
        lambda: move("/a", "/a/b"),
        lambda: move("/a", "/a"),
        lambda: wrap("/"),
        lambda: wrap("/a/*"),
        lambda: unwrap("/m/~"),
        lambda: unwrap("a"),
    ],
)
def test_invalid_moves_and_wraps_raise_when_created(create: object) -> None:
    """A path these helpers can't take fails when the migration file loads."""
    with pytest.raises(ValueError):
        create()


def test_moving_and_wrapping_end_to_end() -> None:
    """A generated file moves and wraps the data and loses none of it."""
    old = obj(a=obj(b=S, c=N), tags=S)
    new = obj(a=obj(c=N), b=S, tags={"type": "array", "items": S})
    assert calls(old, new) == ["move('/a/b', '/b'),", "wrap('/tags'),"]
    migrate = load(scaffold(old, new))["migrate"]
    document = {"a": {"b": "x", "c": 1}, "tags": "t"}
    assert migrate(document) == {"a": {"c": 1}, "b": "x", "tags": ["t"]}
    assert document == {"a": {"b": "x", "c": 1}, "tags": "t"}
    assert migrate({"a": {"c": 1}}) == {"a": {"c": 1}}
    unwrapping = load(scaffold(new, old))["migrate"]
    assert unwrapping({"a": {"c": 1}, "b": "x", "tags": ["t"]}) == {
        "a": {"b": "x", "c": 1},
        "tags": "t",
    }
    with pytest.raises(ValueError, match="/tags"):
        unwrapping({"tags": ["t", "u"]})


def test_change_inside_all_of_end_to_end() -> None:
    """A change in an `allOf` branch gets a plain step at the data path, which runs."""
    old = obj(pet={"allOf": [obj(name=S, legacy=S), obj(age=N)]})
    new = obj(
        pet={"allOf": [obj(name=S), {**obj(age=N, size={"default": 1}), "required": ["size"]}]}
    )
    assert calls(old, new) == ["drop('/pet/legacy'),", "fill('/pet/size', 1),"]
    migrate = load(scaffold(old, new))["migrate"]
    assert migrate({"pet": {"name": "a", "legacy": "b"}}) == {"pet": {"name": "a", "size": 1}}


def test_regrouping_into_all_of_end_to_end() -> None:
    """Properties regrouped into an `allOf` need no step, and documents pass unchanged."""
    old = obj(pet={**obj(name=S, age=N), "additionalProperties": False})
    new = obj(
        pet={"type": "object", "additionalProperties": False, "allOf": [obj(name=S), obj(age=N)]}
    )
    assert [change.severity for change in diff(old, new)] == ["compatible"] * 3
    assert load(scaffold(old, new))["migrate"]({"pet": {"name": "a"}}) == {"pet": {"name": "a"}}


@pytest.mark.parametrize(
    ("step", "before", "after"),
    [
        (
            when("/p", "kind", "cat", drop("/x")),
            {"p": {"kind": "cat", "x": 1}},
            {"p": {"kind": "cat"}},
        ),
        (
            when("/p", "kind", "cat", drop("/x")),
            {"p": {"kind": "dog", "x": 1}},
            {"p": {"kind": "dog", "x": 1}},
        ),
        (when("/p", "kind", "cat", drop("/x")), {"p": ["cat"]}, {"p": ["cat"]}),
        # Compared as JSON: `1` is not `true`.
        (when("/", "n", 1, fill("/m", 0)), {"n": True}, {"n": True}),
        (when("/", "n", True, fill("/m", 0)), {"n": True}, {"n": True, "m": 0}),
        (when("/", "n", 1, fill("/m", 0)), {"n": 1}, {"n": 1, "m": 0}),
        # Through `*`, each element on its own.
        (
            when("/rows/*", "kind", "a", drop("/x")),
            {"rows": [{"kind": "a", "x": 1}, {"kind": "b", "x": 2}]},
            {"rows": [{"kind": "a"}, {"kind": "b", "x": 2}]},
        ),
        # Nested in another `when`, with paths relative to each node.
        (
            when("/p", "kind", "a", when("/q", "kind", "b", drop("/x"))),
            {"p": {"kind": "a", "q": {"kind": "b", "x": 1}}},
            {"p": {"kind": "a", "q": {"kind": "b"}}},
        ),
        # Nested in `recursive`, at every level.
        (
            recursive("/", ["/next"], when("/", "kind", "a", drop("/x"))),
            {"kind": "a", "x": 1, "next": {"kind": "b", "x": 2, "next": {"kind": "a", "x": 3}}},
            {"kind": "a", "next": {"kind": "b", "x": 2, "next": {"kind": "a"}}},
        ),
        (when_type("/v", "object", drop("/x")), {"v": {"x": 1}}, {"v": {}}),
        (when_type("/v", "object", drop("/x")), {"v": "x"}, {"v": "x"}),
    ],
)
def test_when(step: object, before: object, after: object) -> None:
    """Dispatch steps run their steps only on the nodes of their kind."""
    assert apply([step], before) == after


def test_when_refuses_an_object_without_the_field() -> None:
    """Every branch requires the field, so an object without it doesn't fit the old schema."""
    with pytest.raises(ValueError, match="^/p: 'kind' is missing"):
        apply([when("/p", "kind", "cat", drop("/x"))], {"p": {"x": 1}})


@pytest.mark.parametrize(
    ("value", "json_type", "expected"),
    [
        (1, "integer", True),
        (1.0, "integer", True),
        (1.5, "integer", False),
        (True, "integer", False),
        (True, "boolean", True),
        (1, "number", True),
        (False, "number", False),
        (None, "null", True),
        ("x", "string", True),
        ([], "array", True),
        ({}, "object", True),
        ([], "object", False),
    ],
)
def test_when_type_reads_types_as_json_schema(
    value: object, json_type: str, expected: bool
) -> None:
    """A bool is no number and an integral float is an integer, as in JSON Schema."""
    seen: list = []
    apply([when_type("/", json_type, seen.append)], value)
    assert bool(seen) == expected


def test_when_type_refuses_an_unknown_type() -> None:
    """A type name that isn't JSON's fails when the file loads."""
    with pytest.raises(ValueError):
        when_type("/", "float")


def pet(*branches: dict, keyword: str = "oneOf") -> dict:
    """Build a schema whose property `pet` has the given branches."""
    return obj(pet={keyword: list(branches)})


def kind(value: object, **properties: object) -> dict:
    """Build an object branch whose required `kind` is fixed to `value`."""
    required = ["kind", *(name for name, schema in properties.items() if "default" in schema)]
    return {**obj(kind={"const": value}, **properties), "required": required}


def test_discriminated_steps_are_grouped_per_branch() -> None:
    """Every step of one branch runs inside one `when`, relative to the node."""
    old = pet(kind("cat", a=S, b=S), kind("dog", c=S))
    new = pet(kind("cat", d={"default": 0}), kind("dog"))
    assert calls(old, new) == [
        "when(",
        "'/pet',",
        "'kind',",
        "'cat',",
        "drop('/a'),",
        "drop('/b'),",
        "fill('/d', 0),",
        "),",
        "when(",
        "'/pet',",
        "'kind',",
        "'dog',",
        "drop('/c'),",
        "),",
    ]
    migrate = load(scaffold(old, new))["migrate"]
    assert migrate({"pet": {"kind": "cat", "a": 1, "c": 2}}) == {
        "pet": {"kind": "cat", "c": 2, "d": 0}
    }
    assert migrate({"pet": {"kind": "dog", "a": 1, "c": 2}}) == {"pet": {"kind": "dog", "a": 1}}


def test_removed_branch_raises_only_for_its_kind() -> None:
    """Documents of a removed branch need a decision; the others migrate."""
    old, new = pet(kind("cat"), kind("dog")), pet(kind("cat"))
    assert calls(old, new) == [
        "when(",
        "'/pet',",
        "'kind',",
        "'dog',",
        "todo('/', 'branch removed'),",
        "),",
    ]
    migrate = load(scaffold(old, new))["migrate"]
    assert migrate({"pet": {"kind": "cat"}}) == {"pet": {"kind": "cat"}}
    with pytest.raises(NotImplementedError, match="branch removed"):
        migrate({"pet": {"kind": "dog"}})


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        # Values that clash as labels fall back to the index, so the branch
        # keeps its path while its value changes: documents of the old value
        # are no longer of the new kind.
        (
            pet(kind("1", x=S), kind(1)),
            pet(kind("2"), kind(2)),
            [
                "todo('/pet/oneOf:0/kind', 'const changed'),",
                "todo('/pet/oneOf:0/x', 'path removed'),",
                "todo('/pet/oneOf:1/kind', 'const changed'),",
            ],
        ),
        # A fixed property some branch doesn't require can be missing from
        # a document, which then shows no branch.
        (
            pet(obj(kind={"const": "cat"}, x=S), obj(kind={"const": "dog"})),
            pet(obj(kind={"const": "cat"}), obj(kind={"const": "dog"})),
            ["todo('/pet/oneOf:0/x', 'path removed'),"],
        ),
        # Nothing tells two object branches apart.
        (
            pet(obj(a=S, x=S), obj(b=S)),
            pet(obj(a=S), obj(b=S)),
            ["todo('/pet/oneOf:0/x', 'path removed'),"],
        ),
        # `integer` overlaps `number`, so type doesn't tell them apart.
        (
            pet({"type": "integer"}, {**obj(x=S), "type": "number"}),
            pet({"type": "integer"}, {"type": "number"}),
            ["todo('/pet/oneOf:1/x', 'path removed'),"],
        ),
        # A map inside a branch also covers keys the node declares itself,
        # whose own schema may still describe the value.
        (
            obj(m={"allOf": [{"additionalProperties": obj(x=S)}], "properties": {"id": obj(x=S)}}),
            obj(m={"allOf": [{"additionalProperties": obj()}], "properties": {"id": obj(x=S)}}),
            ["todo('/m/allOf:0/~/x', 'path removed'),"],
        ),
        # A branch inside a branch is not dispatched.
        (
            pet({"type": "object", "anyOf": [obj(x=S), {"type": "string"}]}, {"type": "string"}),
            pet({"type": "object", "anyOf": [obj(), {"type": "string"}]}, {"type": "string"}),
            ["todo('/pet/oneOf:0/anyOf:0/x', 'path removed'),"],
        ),
    ],
)
def test_branches_left_to_a_person(old: dict, new: dict, expected: list) -> None:
    """Where nothing in the data tells the branch, or its kind changed, the step is a `todo`."""
    assert calls(old, new) == expected


def test_type_dispatch_end_to_end() -> None:
    """A string or an object: the object's steps run on objects only."""
    old = obj(v={"oneOf": [{"type": "string"}, obj(x=S)]})
    new = obj(v={"oneOf": [{"type": "string"}, obj()]})
    assert calls(old, new) == ["when_type(", "'/v',", "'object',", "drop('/x'),", "),"]
    migrate = load(scaffold(old, new))["migrate"]
    assert migrate({"v": {"x": "a"}}) == {"v": {}}
    assert migrate({"v": "x"}) == {"v": "x"}


def test_discriminator_option_in_migration() -> None:
    """A named discriminator picks the property the steps dispatch on."""
    both = ["a", "b"]
    old = pet(
        {**obj(a={"const": "x"}, b={"const": "cat"}, z=S), "required": both},
        {**obj(a={"const": "y"}, b={"const": "dog"}), "required": both},
    )
    new = pet(
        {**obj(a={"const": "x"}, b={"const": "cat"}), "required": both},
        {**obj(a={"const": "y"}, b={"const": "dog"}), "required": both},
    )
    assert calls(old, new)[2:4] == ["'a',", "'x',"]
    assert calls(old, new, discriminator="b")[2:4] == ["'b',", "'cat',"]


@pytest.mark.parametrize(
    ("old", "new", "options"),
    [
        (pet(kind("cat", a=S), kind("dog")), pet(kind("cat")), {"validate": True}),
        (pet(kind("cat", a=S), kind("dog")), pet(kind("cat")), {}),
        (obj(v={"oneOf": [S, obj(x=S)]}), obj(v={"oneOf": [S, obj()]}), {}),
    ],
)
def test_dispatching_file_passes_lint(old: dict, new: dict, options: dict) -> None:
    """A file with dispatch steps passes the same lint rules."""
    done = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--ignore", "E501", "--stdin-filename", "m.py"],
        input=scaffold(old, new, **options),
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout
