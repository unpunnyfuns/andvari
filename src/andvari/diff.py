"""Compare two versions of a JSON Schema and say what changed.

The comparison works on what the schemas say, not on which data they accept:

1. `inline_refs` replaces every local `$ref` with the thing it points at, so a
   change inside a shared definition shows up at each place that uses it.
   Definitions that refer to each other stay as `$ref` and are compared
   once each, under a path that starts with the reference.
2. `flatten` turns the schema into a flat table: one row per field, keyed by a
   path such as `/address/street`, holding the keywords set on that field.
3. `compare` goes through the two tables row by row and keyword by keyword,
   and `classify` labels each difference with a severity. A removed path
   and an added one that hold the same data are one move. `diff` runs all
   three steps on two schemas.

Only `properties`, `items`, `additionalProperties`, `patternProperties`,
`prefixItems` and the branches of `oneOf`, `anyOf` and `allOf` are followed
into. Everything else on a field (`not`, `if`, `pattern`, ...) is compared as
one value: if it differs at all, that is reported, with no attempt to work out
what the difference means.
"""

import hashlib
import json
import re
from typing import NamedTuple
from urllib.parse import unquote

# Keywords whose values are plain data, not schemas. A `{"$ref": ...}` object
# found inside one of these is somebody's example or default, not a reference.
DATA = ("enum", "const", "default", "examples")

# Keywords whose value is a map from a name to a schema. The keys of such a
# map are names chosen by the schema author, so a property may be called
# `default` or `enum` and still hold a schema with references in it.
NAME_MAPS = (
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
    "dependencies",
)

# Keywords that affect which data is valid, in any draft from 4 to 2020-12,
# and the keys `flatten` itself puts on a row. Every other keyword
# (`title`, `deprecated`, `readOnly`, `$id`, `x-...`, editor hints, ...)
# describes a field without constraining its value, so is an annotation.
VALIDATION = frozenset(
    {
        "$ref",
        "$dynamicRef",
        "$recursiveRef",
        "$schema",
        "allOf",
        "anyOf",
        "oneOf",
        "not",
        "if",
        "then",
        "else",
        "dependentSchemas",
        "dependencies",
        "prefixItems",
        "items",
        "additionalItems",
        "contains",
        "properties",
        "patternProperties",
        "additionalProperties",
        "propertyNames",
        "unevaluatedItems",
        "unevaluatedProperties",
        "type",
        "enum",
        "const",
        "multipleOf",
        "maximum",
        "exclusiveMaximum",
        "minimum",
        "exclusiveMinimum",
        "maxLength",
        "minLength",
        "pattern",
        "maxItems",
        "minItems",
        "uniqueItems",
        "maxContains",
        "minContains",
        "maxProperties",
        "minProperties",
        "required",
        "dependentRequired",
        "format",
        "required names",
        "schema",
        "branch of",
    }
)

# Keywords whose removal can narrow a schema, although constraints are
# conjunctive. Without `properties`, `patternProperties` or `prefixItems`,
# `additionalProperties` or `items` applies to more of the data. Without
# `minContains` its default of 1 applies. Without `$schema` the dialect changes.
NARROWING_REMOVALS = ("properties", "patternProperties", "prefixItems", "minContains", "$schema")

LOWER_BOUNDS = ("minimum", "exclusiveMinimum", "minLength", "minItems", "minProperties")
UPPER_BOUNDS = ("maximum", "exclusiveMaximum", "maxLength", "maxItems", "maxProperties")

# The only keywords for which the direction of a change to a value is judged.
# For these a change can be a loosening (accepts more than before) and
# therefore harmless. A change to the value of any other validation keyword is
# always reported as breaking.
RELAXABLE = ("required", "required names", "type", "enum", *LOWER_BOUNDS, *UPPER_BOUNDS)

# Keywords holding a list of schemas whose branches are followed into, each
# on a path segment of its own such as `oneOf:cat`.
COMBINATORS = ("oneOf", "anyOf", "allOf")

# Keywords for values that are not named by a property, by the start of the
# path segment each is followed into: `~` for `additionalProperties`,
# `~{regex}` for each pattern of `patternProperties`, `~[n]` for each element
# of `prefixItems`. `escape` writes every `~` in a name as `~0`, so no
# property name can produce one of these segments.
SEGMENTS = {"~": "additionalProperties", "~{": "patternProperties", "~[": "prefixItems"}

# An array index in a JSON Pointer: decimal, without leading zeros.
INDEX = re.compile(r"0|[1-9][0-9]*")

# Stands for "this keyword is not set", which is different from it being set
# to null. `None` cannot be used because `{"const": null}` is a real schema.
MISSING = object()

# The severities, most serious first.
SEVERITIES = ("breaking", "warning", "compatible", "annotation")

# The start of the reason for a path that moved; the new path follows it.
MOVED = "moved to "


class SchemaError(Exception):
    """The input cannot be compared: a bad `$ref`, or two fields on one path."""


class Change(NamedTuple):
    """One difference between the old and the new schema.

    `keyword` is None when a whole field was added or removed, and the name of
    the keyword when a field exists in both and one of its keywords differs.

    `old` and `new` hold what was there before and after, so that whoever acts
    on a change does not have to look it up again. For a keyword they are its
    two values. For a whole field they are its row from `flatten`, and for a
    moved field its two rows. For a combinator they are its branches, as a
    table of `path -> row`. The side that has nothing is `MISSING`.
    """

    path: str
    keyword: str | None
    severity: str
    reason: str
    old: object = MISSING
    new: object = MISSING


def canonical(value: object) -> str:
    """Serialise JSON so that equal values always give equal text.

    Keys are sorted and whitespace is removed, so two files that differ only
    in key order or formatting produce the same string.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def fingerprint(schema: object) -> str:
    """Return the SHA-256 of the canonical form: the identity of a schema version."""
    return hashlib.sha256(canonical(schema).encode("utf-8")).hexdigest()


def resolve(root: object, ref: str) -> object:
    """Follow a local `$ref` such as `#/definitions/address` from the schema root.

    Anything that does not point inside this document is refused. Fetching
    another file would make the result depend on something outside the input.
    """
    if not ref.startswith("#"):
        raise SchemaError(f"$ref outside this schema: {ref}")
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        raise SchemaError(f"unresolvable $ref: {ref}")

    node = root
    # The fragment is percent-encoded as part of a URI. Decoding comes before
    # splitting, and `~` escapes are undone after, as RFC 6901 section 6 says.
    for raw in unquote(ref[2:]).split("/"):
        token = unescape(raw)
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif isinstance(node, list) and INDEX.fullmatch(token) and int(token) < len(node):
            node = node[int(token)]
        else:
            raise SchemaError(f"unresolvable $ref: {ref}")
    return node


def references(node: object) -> list[str]:
    """Return every `$ref` string inside a schema, without following any of them.

    Values of the data keywords are skipped, and every value under a name map
    is a schema whatever its name, as in `expand`.
    """
    if isinstance(node, list):
        return [ref for item in node for ref in references(item)]
    if not isinstance(node, dict):
        return []
    found = [node["$ref"]] if isinstance(node.get("$ref"), str) else []
    for key, value in node.items():
        if key in DATA:
            continue
        if key in NAME_MAPS and isinstance(value, dict):
            found += [ref for child in value.values() for ref in references(child)]
        else:
            found += references(value)
    return found


def graph(root: dict) -> dict[str, list[str]]:
    """Return, for each local `$ref` in the schema, the references its target holds.

    `#` is left out: a reference to the whole document is always left in
    place by `inline_refs`, so it is never part of a cycle that needs one.
    A reference that does not resolve has no edges here; `expand` raises on it.
    """
    pending = [ref for ref in references(root) if ref != "#"]
    edges: dict[str, list[str]] = {}
    while pending:
        ref = pending.pop()
        if ref in edges:
            continue
        try:
            target = resolve(root, ref)
        except SchemaError:
            edges[ref] = []
            continue
        edges[ref] = sorted({inner for inner in references(target) if inner != "#"})
        pending += edges[ref]
    return edges


def components(edges: dict[str, list[str]]) -> dict[str, frozenset[str]]:
    """Return the strongly connected component of each node, by Tarjan's algorithm.

    A list of nodes still to finish stands in for recursion, so a long chain
    of references cannot hit Python's recursion limit.
    """
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    found: dict[str, frozenset[str]] = {}

    def enter(node: str) -> None:
        index[node] = low[node] = len(index)
        stack.append(node)
        on_stack.add(node)

    for start in sorted(edges):
        if start in index:
            continue
        enter(start)
        work = [(start, iter(edges[start]))]
        while work:
            node, outgoing = work[-1]
            for target in outgoing:
                if target not in index:
                    enter(target)
                    work.append((target, iter(edges[target])))
                    break
                if target in on_stack:
                    low[node] = min(low[node], index[target])
            else:
                work.pop()
                if work:
                    above = work[-1][0]
                    low[above] = min(low[above], low[node])
                if low[node] == index[node]:
                    members = []
                    while not members or members[-1] != node:
                        members.append(stack.pop())
                        on_stack.discard(members[-1])
                    for member in members:
                        found[member] = frozenset(members)
    return found


def tangles(root: dict) -> dict[str, frozenset[str]]:
    """Return each mutually recursive reference with the references in its cycle.

    These are the references whose component has two or more members.
    Inlining them would unroll every order in which the cycle can be walked,
    which grows exponentially, so they stay as `$ref`. A reference that only
    refers to itself is not here: `expand` stops it at the second level.
    """
    return {ref: group for ref, group in components(graph(root)).items() if len(group) > 1}


def expand(
    node: object, root: object, active: frozenset[str], kept: frozenset[str] = frozenset()
) -> object:
    """Return a copy of `node` with every local `$ref` replaced by its target.

    `active` holds the references currently being expanded. Meeting one of them
    again means the schema is recursive; that reference is left as it is, which
    is what stops the expansion from running forever. A reference in `kept`
    is always left as it is, with its sibling keywords beside it.
    """
    if isinstance(node, list):
        return [expand(item, root, active, kept) for item in node]
    if not isinstance(node, dict):
        return node

    def walk(key: str, value: object) -> object:
        # Data values are left alone. The keys of a name map are names, not
        # keywords, so each value under one is a schema whatever its name.
        if key in DATA:
            return value
        if key in NAME_MAPS and isinstance(value, dict):
            return {name: expand(child, root, active, kept) for name, child in value.items()}
        return expand(value, root, active, kept)

    # Expand everything nested in this node first.
    walked = {key: walk(key, value) for key, value in node.items()}

    ref = node.get("$ref")
    if not isinstance(ref, str) or ref in active or ref in kept:
        return walked

    target = expand(resolve(root, ref), root, active | {ref}, kept)
    siblings = {key: value for key, value in walked.items() if key != "$ref"}

    if not siblings:
        return target

    # Keywords written next to the `$ref` apply in addition to the target.
    # They can simply be merged in when every keyword the two share has the
    # same value on both sides, because then neither overwrites anything.
    if isinstance(target, dict):
        shared = target.keys() & siblings.keys()
        if all(canonical(target[key]) == canonical(siblings[key]) for key in shared):
            return {**target, **siblings}

    # If a shared keyword differs, merging would let one side overwrite the
    # other and hide a change to the overwritten one. Keeping both under
    # `allOf` says the same thing and loses nothing.
    return {"allOf": [target, siblings]}


def inline_refs(schema: dict) -> dict:
    """Return the schema with local references expanded and definitions removed.

    A reference to a mutually recursive definition is left in place.

    The definitions are dropped because their content now sits wherever it is
    used. A definition nothing refers to therefore disappears here, which is
    why a change to one alters the fingerprint but lists no change.
    """
    # Starting with "#" as active makes a reference to the whole document
    # count as recursive from the outset.
    expanded = expand(schema, schema, frozenset({"#"}), frozenset(tangles(schema)))
    return {key: value for key, value in expanded.items() if key not in ("definitions", "$defs")}


def reachable(schema: dict) -> set[str]:
    """Return the mutually recursive references the schema uses outside its definitions."""
    edges = graph(schema)
    outside = {key: value for key, value in schema.items() if key not in ("definitions", "$defs")}
    pending = [ref for ref in references(outside) if ref in edges]
    seen: set[str] = set()
    while pending:
        ref = pending.pop()
        if ref not in seen:
            seen.add(ref)
            pending += edges[ref]
    return seen & tangles(schema).keys()


def table(schema: dict, refs: set[str], discriminator: str | None = None) -> dict:
    """Flatten the schema, then each reference in `refs` under its own path.

    A mutually recursive definition stays a `$ref` wherever it is used, so
    its content is compared once, at paths that start with the reference
    such as `#/definitions/b/name`. Such a path can't clash with one of the
    document, which starts with `/`. A reference this version can't resolve
    has no rows, so its definition shows as removed or added.
    """
    kept = frozenset(tangles(schema))
    out = flatten(inline_refs(schema), discriminator=discriminator)
    for ref in sorted(refs):
        try:
            target = resolve(schema, ref)
        except SchemaError:
            continue
        expanded = expand(target, schema, frozenset({"#", ref}), kept)
        flatten(expanded, ref, False, out, discriminator)
    return out


def tables(old: dict, new: dict, discriminator: str | None = None) -> tuple[dict, dict]:
    """Return the tables `compare` takes for two schemas.

    Each version gets the mutually recursive definitions either one uses, so
    one used in a single version is compared rather than missing.
    """
    refs = reachable(old) | reachable(new)
    return table(old, refs, discriminator), table(new, refs, discriminator)


def escape(name: str) -> str:
    """Escape `~` and `/` in a path segment so the path stays unambiguous."""
    return name.replace("~", "~0").replace("/", "~1")


def unescape(segment: str) -> str:
    """Undo `escape`: `~1` is a slash and `~0` is a tilde inside a name.

    The order matters. Replacing `~0` first would turn the name `~1`, escaped
    as `~01`, into a slash.
    """
    return segment.replace("~1", "/").replace("~0", "~")


def special(segment: str) -> bool:
    """Say whether a path segment stands for one of `SEGMENTS`, not for a property."""
    return segment[:2] in SEGMENTS


def last(path: str) -> str:
    """Return the final segment of a path: `/a/b` gives `b`, and `/` gives nothing."""
    return path.rsplit("/", 1)[-1]


def constant(node: object) -> object:
    """Return the one value a schema or row allows by `const` or a one-value `enum`, or MISSING."""
    if not isinstance(node, dict):
        return MISSING
    if "const" in node:
        return node["const"]
    enum = node.get("enum")
    return enum[0] if isinstance(enum, list) and len(enum) == 1 else MISSING


def text_label(value: object) -> str:
    """Return a label for a value: a string as it is, anything else as canonical JSON."""
    return value if isinstance(value, str) else canonical(value)


def declared(node: object) -> str | None:
    """Return the `propertyName` of an OpenAPI-style `discriminator` keyword, if there is one."""
    found = node.get("discriminator") if isinstance(node, dict) else None
    name = found.get("propertyName") if isinstance(found, dict) else None
    return name if isinstance(name, str) else None


def pick(views: list[dict[str, tuple[object, bool]]], named: list[str | None]) -> str | None:
    """Return the property whose fixed value tells the branches apart, or None.

    Each view holds, for one branch, the properties with a fixed value as
    `name -> (value, required)`. A property qualifies when every branch
    requires it and fixes it, and no two values are equal as JSON. A
    property some branch doesn't require can be missing from a document of
    that branch, which then shows no branch at all. The names in `named`
    are tried first, in order. Otherwise the alphabetically first wins, so
    the choice never depends on key order. `*` is left out, because its row
    can't be told from the items of an array.
    """

    def fits(name: str | None) -> bool:
        if name is None or name == "*":
            return False
        if not all(name in view and view[name][1] for view in views):
            return False
        values = {canonical(view[name][0]) for view in views}
        return len(values) == len(views)

    for name in named:
        if fits(name):
            return name
    shared = sorted(name for name in set.intersection(*map(set, views)) if fits(name))
    return shared[0] if shared else None


def schema_views(branches: list) -> list[dict[str, tuple[object, bool]]]:
    """Return the view `pick` takes of each branch schema."""
    views = []
    for branch in branches:
        node = branch if isinstance(branch, dict) else {}
        properties = node.get("properties")
        names = node.get("required")
        view = {}
        for name, child in properties.items() if isinstance(properties, dict) else ():
            value = constant(child)
            if value is not MISSING:
                view[name] = (value, isinstance(names, list) and name in names)
        views.append(view)
    return views


def discriminator_of(node: dict, keyword: str, discriminator: str | None = None) -> str | None:
    """Return the property that tells the `oneOf` or `anyOf` branches of `node` apart.

    An OpenAPI-style `discriminator` keyword on the node comes first, then
    the name the caller gives, then the automatic rule of `pick`. `allOf`
    branches all apply at once, so they have none.
    """
    if keyword == "allOf":
        return None
    return pick(schema_views(node[keyword]), [declared(node), discriminator])


def branch_labels(branches: list, discriminator: str | None = None) -> list[str]:
    """Name each branch of a combinator: its `const`, else its `title`, else its index.

    With a `discriminator`, each branch is named by that property's value
    instead. A single-value `enum` counts as a `const`, so rewriting one as
    the other keeps the label.

    A name that stays with the branch means a third party inserting or
    reordering branches does not make every branch after it look changed.
    Names that clash cannot tell branches apart, so then all fall back to the
    index.
    """
    labels = []
    for index, branch in enumerate(branches):
        node = branch if isinstance(branch, dict) else {}
        value = constant(node)
        if discriminator is not None:
            labels.append(text_label(constant(node["properties"][discriminator])))
        elif value is not MISSING:
            labels.append(text_label(value))
        elif isinstance(node.get("title"), str):
            labels.append(node["title"])
        else:
            labels.append(str(index))
    if len(set(labels)) < len(labels):
        labels = [str(index) for index in range(len(branches))]
    return [escape(label) for label in labels]


def flatten(
    node: object,
    path: str = "/",
    required: bool = False,
    out: dict | None = None,
    discriminator: str | None = None,
) -> dict:
    """Turn a schema into a table of `path -> keywords set on that field`.

    The root is `/`, a property is `/name`, the items of an array are `/name/*`,
    a branch of a combinator is `/name/oneOf:label`. The values of other
    properties are `/name/~`, the values of a pattern are `/name/~{regex}`,
    and an element of `prefixItems` is `/name/~[0]`. Each row carries a
    `required` flag saying whether the parent demands the field, followed by
    the field's own keywords exactly as written.

    `discriminator` names the property to label `oneOf` and `anyOf` branches
    by where every branch requires and fixes it.
    """
    out = {} if out is None else out

    # A property literally named `*` beside `items` would land on the same
    # path as the items. One row would silently replace the other, so stop.
    if path in out:
        raise SchemaError(f"two schemas share the path {path}")

    # A schema may be `true` or `false` instead of an object. Record the value
    # so that a change between them is still seen.
    if not isinstance(node, dict):
        out[path] = {"required": required, "schema": node}
        return out

    # The keywords that are followed into rather than stored on the row.
    # A boolean `additionalProperties` holds no schema to follow, and an
    # empty or malformed combinator, `patternProperties` or `prefixItems` has
    # nothing in it to follow. Those stay on the row as a whole value.
    walked = {
        key
        for key in ("properties", "items", "additionalProperties")
        if isinstance(node.get(key), dict)
    }
    walked |= {key for key in COMBINATORS if isinstance(node.get(key), list) and node[key]}
    if isinstance(node.get("patternProperties"), dict) and node["patternProperties"]:
        walked.add("patternProperties")
    if isinstance(node.get("prefixItems"), list) and node["prefixItems"]:
        walked.add("prefixItems")
    skipped = walked | {"required", "definitions", "$defs"}
    out[path] = {
        "required": required,
        **{key: value for key, value in node.items() if key not in skipped},
    }

    properties = node["properties"] if "properties" in walked else {}

    # `required` lists names on the parent. It is turned into a flag on each
    # child row, so that "this field became required" is a change to the field.
    names = node.get("required", [])
    if not isinstance(names, list):
        # Not a list, so not understood. Keep it visible instead of ignoring it.
        out[path]["required names"] = names
        names = []
    else:
        # Names that are required but not declared have no child row to carry
        # the flag. Keep them on the parent so a change to them is not lost.
        undeclared = [name for name in names if name not in properties]
        if undeclared:
            out[path]["required names"] = undeclared

    def down(child: object, at: str, needed: bool = False) -> None:
        flatten(child, at, needed, out, discriminator)

    prefix = "" if path == "/" else path
    for name, child in properties.items():
        down(child, f"{prefix}/{escape(name)}", name in names)
    if "items" in walked:
        down(node["items"], f"{prefix}/*")
    if "additionalProperties" in walked:
        down(node["additionalProperties"], f"{prefix}/~")
    if "patternProperties" in walked:
        for pattern, child in node["patternProperties"].items():
            down(child, f"{prefix}/~{{{escape(pattern)}}}")
    if "prefixItems" in walked:
        for index, child in enumerate(node["prefixItems"]):
            down(child, f"{prefix}/~[{index}]")
    for key in COMBINATORS:
        if key in walked:
            labels = branch_labels(node[key], discriminator_of(node, key, discriminator))
            for label, branch in zip(labels, node[key], strict=True):
                down(branch, f"{prefix}/{key}:{label}")
                # Mark the row as a branch. The path alone cannot say so,
                # because a property may be named `oneOf:cat` as well.
                out[f"{prefix}/{key}:{label}"]["branch of"] = key
    return out


def loosened(key: str, old: object, new: object) -> bool:
    """Say whether a relaxable keyword now accepts at least everything it did before."""
    if key == "required":
        return not new

    if key == "required names":
        # Fewer undeclared names to demand is a loosening, any new one is not.
        if not (isinstance(old, list) and isinstance(new, list)):
            return False
        old_names = [canonical(name) for name in old]
        return all(canonical(name) in old_names for name in new)

    if key in ("type", "enum"):
        # Both keywords name a set of allowed things. It is a loosening when
        # every old member is still there. Members are compared in canonical
        # form so that `1` and `true`, or two equal objects, are told apart
        # correctly.
        old_values = [canonical(v) for v in (old if isinstance(old, list) else [old])]
        new_values = [canonical(v) for v in (new if isinstance(new, list) else [new])]
        if key == "type" and '"number"' in new_values:
            # Every integer is a number, so `number` also allows `integer`.
            new_values.append('"integer"')
        return all(value in new_values for value in old_values)

    # What is left are the numeric bounds. A bound that is not a number is not
    # understood, and is never called a loosening. `bool` is excluded on
    # purpose: in Python it would otherwise pass as an integer.
    if not all(type(value) in (int, float) for value in (old, new)):
        return False
    if key in UPPER_BOUNDS:
        return new >= old
    return new <= old


def classify(key: str, old: object, new: object) -> tuple[str, str]:
    """Label one keyword difference on a field with a severity and a reason."""
    if old is MISSING:
        verb = "added"
    elif new is MISSING:
        verb = "removed"
    else:
        verb = "changed"

    if key not in VALIDATION:
        return "annotation", f"{key} {verb}"

    # A newly added constraint is breaking for every keyword.
    if old is MISSING:
        return "breaking", f"{key} added"

    # Constraints are conjunctive, so taking one away cannot reject anything
    # that was accepted, except where its absence widens another keyword.
    if new is MISSING:
        severity = "breaking" if key in NARROWING_REMOVALS else "compatible"
        return severity, f"{key} removed"

    # Outside the relaxable set nothing is known about direction, so any
    # changed value needs a person to look at it.
    if key not in RELAXABLE:
        return "breaking", f"{key} changed"

    if loosened(key, old, new):
        # A longer `enum` is harmless to existing data, but it is a new choice
        # that whoever displays the field has to know about.
        severity = "warning" if key == "enum" else "compatible"
        return severity, f"{key} loosened"

    return "breaking", f"{key} changed"


def one_line(text: str) -> str:
    """Return `text` with line breaks and other unprintable characters escaped.

    Property names and keywords come from the schema, which someone else
    writes. A line break inside one would otherwise start a new line wherever
    the text is printed: a second, made-up result in a CI log, or a line of
    code after a comment in a generated file.
    """
    return "".join(
        char if char.isprintable() else char.encode("unicode_escape").decode("ascii")
        for char in text
    )


def describe(change: Change) -> str:
    """Return the one line that stands for a change: severity, path, keyword, reason."""
    line = f"{change.severity}  {change.path}  {change.keyword or '-'}  {change.reason}"
    return one_line(line)


def parent(path: str) -> str:
    """Return the path one level up: `/a/b` gives `/a`, and `/a` gives `/`."""
    return path.rsplit("/", 1)[0] or "/"


def branched(table: dict) -> set:
    """Return the `(node path, keyword)` pairs whose branches were followed."""
    return {(parent(path), row["branch of"]) for path, row in table.items() if "branch of" in row}


def branches(table: dict, node: str, keyword: str) -> dict:
    """Return the rows of the branches that `keyword` has on `node`, by path."""
    return {
        path: row
        for path, row in table.items()
        if row.get("branch of") == keyword and parent(path) == node
    }


def sides(value: object, added: bool) -> tuple[object, object]:
    """Return `(old, new)` for something that exists in one version only."""
    return (MISSING, value) if added else (value, MISSING)


def branch_change(
    path: str, keyword: str, own: dict, other: dict, added: bool, there: str
) -> Change | None:
    """Label a branch of the combinator `keyword` that exists in one version only.

    `own` is the table of the version that has the branch and `other` the
    table of the version without it, where the node holding the branch is at
    `there`: its own path, or the path it moved to. Returns None when the
    keyword comparison on the row reports the difference instead.
    """
    node = parent(path)
    verb = "added" if added else "removed"
    if (there, keyword) in branched(other):
        # Each `allOf` branch is one more condition to meet, so adding one
        # narrows and removing one widens. Each `oneOf` or `anyOf` branch is
        # one more alternative, which is the other way round. A new
        # alternative is a warning for the same reason a new `enum` value is.
        narrows = added == (keyword == "allOf")
        severity = "breaking" if narrows else "warning" if added else "compatible"
        return Change(path, None, severity, f"branch {verb}", *sides(own[path], added))
    if keyword in other[there]:
        # The other version has the keyword as a whole value, such as an empty
        # list, and the keyword comparison on the row reports the difference.
        return None
    # The whole combinator appeared or went. Its branches would all say the
    # same thing, so it is one change on the node. New conditions are
    # breaking whatever the combinator, and dropping them accepts more.
    severity = "breaking" if added else "compatible"
    present = branches(own, node, keyword)
    return Change(node, keyword, severity, f"{keyword} {verb}", *sides(present, added))


def data_paths(table: dict) -> dict[str, str]:
    """Return the data path of each row: its path without the combinator branches.

    Data doesn't record which branch it matched, so `/pet/allOf:0/name` and
    `/pet/name` describe the same place in a document. The rows say which
    segment is a branch, not the text, because a property may be named
    `allOf:0`. A parent is shorter than its children, so going by length
    finds it first. A row without a parent row, the root or the top of a
    definition under a `#` path, keeps its own path.
    """
    found: dict[str, str] = {}
    for path in sorted(table, key=len):
        up = parent(path)
        if path == "/" or up not in table:
            found[path] = path
        elif "branch of" in table[path]:
            found[path] = found[up]
        else:
            found[path] = f"{'' if found[up] == '/' else found[up]}/{last(path)}"
    return found


def row_changes(
    old_path: str, new_path: str, before: dict, after: dict, followed: tuple[set, set]
) -> list[Change]:
    """List the keyword differences between two rows, at `new_path`.

    The rows are usually at the same path; a moved field compares its row in
    the old table with its row at another path in the new one. `followed`
    holds what `branched` returns for each table.
    """
    a, b = before[old_path], after[new_path]
    found = []
    for key in a.keys() | b.keys():
        old_value = a.get(key, MISSING)
        new_value = b.get(key, MISSING)
        if old_value is MISSING or new_value is MISSING:
            differs = True
        else:
            differs = canonical(old_value) != canonical(new_value)
        if not differs:
            continue
        if (old_path, key) in followed[0] or (new_path, key) in followed[1]:
            # The keyword is missing from one row only because its branches
            # were followed there. It went from a whole value to branches or
            # back, which is a change, not an addition. The side with
            # branches reports those in place of a value.
            if old_value is MISSING:
                old_value = branches(before, old_path, key)
            else:
                new_value = branches(after, new_path, key)
            found.append(Change(new_path, key, "breaking", f"{key} changed", old_value, new_value))
        else:
            severity, reason = classify(key, old_value, new_value)
            found.append(Change(new_path, key, severity, reason, old_value, new_value))
    return found


def candidates(paths: set, table: dict, data: dict, elsewhere: set) -> dict[tuple, list[str]]:
    """Group the topmost of `paths` that may have moved to another data path.

    A candidate is outside every branch, ends in a property name, and its
    data path has no row in the other version, which `elsewhere` holds. Its
    key is its name and its rows, by path relative to it, so a match keeps
    the name and everything below it.
    """
    members: dict[str, list[str]] = {}
    for path in paths:
        if not path.startswith("/"):
            continue
        top = path
        while top != "/" and parent(top) in paths:
            top = parent(top)
        members.setdefault(top, []).append(path)
    found: dict[tuple, list[str]] = {}
    for top, inside in members.items():
        name = last(top)
        if name == "*" or special(name) or data[top] != top or top in elsewhere:
            continue
        rows = sorted(([path[len(top) :], table[path]] for path in inside), key=lambda row: row[0])
        found.setdefault((name, canonical(rows)), []).append(top)
    return found


def moves(before: dict, after: dict, gone: set, fresh: set) -> tuple[dict, dict]:
    """Pair removed paths with added ones that hold the same data.

    Returns `(moved, relocated)`, each from old path to new path. `moved`
    pairs paths with the same data path, such as a property that went into
    an `allOf` branch: the data stays where it is. `relocated` pairs whole
    subtrees with the same name and equal rows at different data paths: the
    data has to move. A pair is made only when it is the one possible match.
    """
    if not gone or not fresh:
        return {}, {}
    old_data, new_data = data_paths(before), data_paths(after)

    def by_data(paths: set, table: dict, data: dict) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for path in paths:
            if "branch of" not in table[path]:
                found.setdefault(data[path], []).append(path)
        return found

    old_by, new_by = by_data(gone, before, old_data), by_data(fresh, after, new_data)
    moved = {
        olds[0]: new_by[key][0]
        for key, olds in old_by.items()
        if len(olds) == 1 and len(new_by.get(key, ())) == 1
    }
    # A branch shares its data path with the node holding it, so it moves
    # with that node, under the same label. Shorter paths first, so a branch
    # inside a branch finds its parent already paired.
    for path in sorted((path for path in gone if "branch of" in before[path]), key=len):
        if parent(path) not in moved:
            continue
        to = f"{moved[parent(path)]}/{last(path)}"
        if to in fresh and before[path]["branch of"] == after[to].get("branch of"):
            moved[path] = to
    old_tops = candidates(gone - moved.keys(), before, old_data, set(new_data.values()))
    new_tops = candidates(fresh - set(moved.values()), after, new_data, set(old_data.values()))
    relocated = {
        olds[0]: new_tops[key][0]
        for key, olds in old_tops.items()
        if len(olds) == 1 and len(new_tops.get(key, ())) == 1
    }
    return moved, relocated


def diff(old: dict, new: dict, discriminator: str | None = None) -> list[Change]:
    """List every difference between two schemas, sorted by path then keyword.

    `discriminator` names the property to label `oneOf` and `anyOf` branches
    by, where every branch requires and fixes it; see `discriminator_of`.
    """
    return compare(*tables(old, new, discriminator))


def regroups(node: str, there: str, before: dict, after: dict, came: dict, changes: dict) -> bool:
    """Say whether an `allOf` added at `node` only regroups what the node already said.

    That is when every row inside its branches moved there unchanged or
    with compatible changes, from the same data path, and the branch rows
    hold no keyword the node at `there` in the old version didn't hold with
    the same value. The data then meets the new schema as it met the old.
    """
    tops = set(branches(after, node, "allOf"))
    old_row = before[there]
    for top in tops:
        for key, value in after[top].items():
            if key in ("required", "branch of"):
                continue
            if key not in old_row or canonical(old_row[key]) != canonical(value):
                return False
    for path in after:
        if path in tops or not any(path.startswith(f"{top}/") for top in tops):
            continue
        moved = changes.get((came.get(path), None))
        if moved is None or moved.severity not in ("compatible", "annotation"):
            return False
    return True


def compare(before: dict, after: dict) -> list[Change]:
    """List every difference between two tables from `flatten`, sorted like `diff`.

    Taking tables rather than schemas lets a caller compare any part it has
    flattened itself, such as one definition on its own.
    """
    gone = before.keys() - after.keys()
    fresh = after.keys() - before.keys()
    # Keyed by path and keyword, because every branch of an added or removed
    # combinator yields the same single change.
    changes = {}

    def record(change: Change | None) -> None:
        if change:
            changes[change.path, change.keyword] = change

    followed = branched(before), branched(after)
    moved, relocated = moves(before, after, gone, fresh)
    landed = set(moved.values()) | set(relocated.values())
    came = {to: old for old, to in moved.items()}
    # Below a path that moved without changing its data path, each path is
    # matched on its own. Below any other path that went or came, the
    # topmost one speaks for the rest.
    quiet_gone = gone - moved.keys()
    quiet_fresh = fresh - set(moved.values())

    # Removed fields. When a whole object goes, only the object is reported,
    # not every field that was inside it.
    for path in gone:
        if path in moved:
            to = moved[path]
            found = row_changes(path, to, before, after, followed)
            severity = min((c.severity for c in found), key=SEVERITIES.index, default="compatible")
            record(Change(path, None, severity, f"{MOVED}{to}", before[path], after[to]))
        elif path in relocated:
            to = relocated[path]
            record(Change(path, None, "breaking", f"{MOVED}{to}", before[path], after[to]))
        elif parent(path) in quiet_gone:
            continue
        elif keyword := before[path].get("branch of"):
            there = moved.get(parent(path), parent(path))
            record(branch_change(path, keyword, before, after, False, there))
        else:
            record(Change(path, None, "breaking", "path removed", old=before[path]))

    # Added fields, with the same rule for whole objects.
    for path in fresh:
        if path in landed or parent(path) in quiet_fresh:
            continue
        if after[path]["required"]:
            record(Change(path, None, "breaking", "required property added", new=after[path]))
        elif keyword := after[path].get("branch of"):
            there = came.get(parent(path), parent(path))
            record(branch_change(path, keyword, after, before, True, there))
        elif path.endswith("/*"):
            # An array that had no item schema accepted anything in it.
            record(Change(path, None, "breaking", "items added", new=after[path]))
        elif special(last(path)):
            # The same holds for the values of other properties, the values
            # of a pattern and an element of a tuple.
            keyword = SEGMENTS[last(path)[:2]]
            record(Change(path, None, "breaking", f"{keyword} added", new=after[path]))
        else:
            record(Change(path, None, "warning", "optional property added", new=after[path]))

    # Fields present in both: compare every keyword either side has.
    for path in before.keys() & after.keys():
        for change in row_changes(path, path, before, after, followed):
            record(change)

    # An `allOf` that only regroups what the node already said narrows
    # nothing. Whether it does is known once every move below it is rated.
    for key, change in changes.items():
        if key[1] == "allOf" and change.reason == "allOf added":
            there = came.get(change.path, change.path)
            if there in before and regroups(change.path, there, before, after, came, changes):
                changes[key] = change._replace(severity="compatible")

    # The loops above run over sets, whose order is not fixed. Sorting makes
    # the output the same on every run.
    return sorted(changes.values(), key=lambda change: (change.path, change.keyword or ""))
