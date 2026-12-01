"""Compare two versions of a JSON Schema and say what changed.

The comparison works on what the schemas say, not on which data they accept:

1. `inline_refs` replaces every local `$ref` with the thing it points at, so a
   change inside a shared definition shows up at each place that uses it.
2. `flatten` turns the schema into a flat table: one row per field, keyed by a
   path such as `/address/street`, holding the keywords set on that field.
3. `diff` compares the two tables row by row and keyword by keyword, and
   `classify` labels each difference with a severity.

Only `properties` and `items` are followed into. Everything else on a field
(`oneOf`, `if`, `pattern`, ...) is compared as one value: if it differs at all,
that is reported, with no attempt to work out what the difference means.
"""

import hashlib
import json
from typing import NamedTuple

# Keywords whose values are plain data, not schemas. A `{"$ref": ...}` object
# found inside one of these is somebody's example or default, not a reference.
DATA = ("enum", "const", "default", "examples")

# Keywords that describe a field without constraining its value.
ANNOTATIONS = ("title", "description", "examples", "$comment", "default")

LOWER_BOUNDS = ("minimum", "exclusiveMinimum", "minLength", "minItems", "minProperties")
UPPER_BOUNDS = ("maximum", "exclusiveMaximum", "maxLength", "maxItems", "maxProperties")

# The only keywords for which the direction of a change is judged. For these a
# change can be a loosening (accepts more than before) and therefore harmless.
# A change to any other keyword is always reported as breaking.
RELAXABLE = ("required", "type", "enum", *LOWER_BOUNDS, *UPPER_BOUNDS)

# Stands for "this keyword is not set", which is different from it being set
# to null. `None` cannot be used because `{"const": null}` is a real schema.
MISSING = object()


class SchemaError(Exception):
    """The input cannot be compared: a bad `$ref`, or two fields on one path."""


class Change(NamedTuple):
    """One difference between the old and the new schema.

    `keyword` is None when a whole field was added or removed, and the name of
    the keyword when a field exists in both and one of its keywords differs.
    """

    path: str
    keyword: str | None
    severity: str
    reason: str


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
    for raw in ref[2:].split("/"):
        # JSON Pointer escapes: `~1` is a slash and `~0` is a tilde inside a name.
        token = raw.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or token not in node:
            raise SchemaError(f"unresolvable $ref: {ref}")
        node = node[token]
    return node


def expand(node: object, root: object, active: frozenset[str]) -> object:
    """Return a copy of `node` with every local `$ref` replaced by its target.

    `active` holds the references currently being expanded. Meeting one of them
    again means the schema is recursive; that reference is left as it is, which
    is what stops the expansion from running forever.
    """
    if isinstance(node, list):
        return [expand(item, root, active) for item in node]
    if not isinstance(node, dict):
        return node

    # Expand everything nested in this node first, leaving data values alone.
    walked = {
        key: value if key in DATA else expand(value, root, active) for key, value in node.items()
    }

    ref = node.get("$ref")
    if not isinstance(ref, str) or ref in active:
        return walked

    target = expand(resolve(root, ref), root, active | {ref})
    siblings = {key: value for key, value in walked.items() if key != "$ref"}

    if not siblings:
        return target

    # Keywords written next to the `$ref` apply in addition to the target.
    # If they do not overlap with the target they can simply be merged in.
    if isinstance(target, dict) and target.keys().isdisjoint(siblings):
        return {**target, **siblings}

    # If they do overlap, merging would let one side overwrite the other and
    # hide a change to the overwritten one. Keeping both under `allOf` says
    # the same thing and loses nothing.
    return {"allOf": [target, siblings]}


def inline_refs(schema: dict) -> dict:
    """Return the schema with local references expanded and definitions removed.

    The definitions are dropped because their content now sits wherever it is
    used. A definition nothing refers to therefore disappears here, which is
    why a change to one alters the fingerprint but lists no change.
    """
    # Starting with "#" as active makes a reference to the whole document
    # count as recursive from the outset.
    expanded = expand(schema, schema, frozenset({"#"}))
    return {key: value for key, value in expanded.items() if key not in ("definitions", "$defs")}


def flatten(node: object, path: str = "/", required: bool = False, out: dict | None = None) -> dict:
    """Turn a schema into a table of `path -> keywords set on that field`.

    The root is `/`, a property is `/name`, the items of an array are `/name/*`.
    Each row carries a `required` flag saying whether the parent demands the
    field, followed by the field's own keywords exactly as written.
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
    walked = {key for key in ("properties", "items") if isinstance(node.get(key), dict)}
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

    prefix = "" if path == "/" else path
    for name, child in properties.items():
        # Escape `/` and `~` in the name so the path stays unambiguous.
        escaped = name.replace("~", "~0").replace("/", "~1")
        flatten(child, f"{prefix}/{escaped}", name in names, out)
    if "items" in walked:
        flatten(node["items"], f"{prefix}/*", False, out)
    return out


def loosened(key: str, old: object, new: object) -> bool:
    """Say whether a relaxable keyword now accepts at least everything it did before."""
    if key == "required":
        return not new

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

    if key in ANNOTATIONS:
        return "annotation", f"{key} {verb}"

    # Outside the relaxable set nothing is known about direction, so any
    # difference needs a person to look at it. A newly added constraint is
    # breaking for every keyword, relaxable or not.
    if key not in RELAXABLE or old is MISSING:
        return "breaking", f"{key} {verb}"

    # Taking a constraint away cannot reject anything that was accepted.
    if new is MISSING:
        return "compatible", f"{key} removed"

    if loosened(key, old, new):
        # A longer `enum` is harmless to existing data, but it is a new choice
        # that whoever displays the field has to know about.
        severity = "warning" if key == "enum" else "compatible"
        return severity, f"{key} loosened"

    return "breaking", f"{key} changed"


def parent(path: str) -> str:
    """Return the path one level up: `/a/b` gives `/a`, and `/a` gives `/`."""
    return path.rsplit("/", 1)[0] or "/"


def diff(old: dict, new: dict) -> list[Change]:
    """List every difference between two schemas, sorted by path then keyword."""
    before = flatten(inline_refs(old))
    after = flatten(inline_refs(new))
    gone = before.keys() - after.keys()
    fresh = after.keys() - before.keys()
    changes = []

    # Removed fields. When a whole object goes, only the object is reported,
    # not every field that was inside it.
    for path in gone:
        if parent(path) not in gone:
            changes.append(Change(path, None, "breaking", "path removed"))

    # Added fields, with the same rule for whole objects.
    for path in fresh:
        if parent(path) in fresh:
            continue
        if after[path]["required"]:
            changes.append(Change(path, None, "breaking", "required property added"))
        elif path.endswith("/*"):
            # An array that had no item schema accepted anything in it.
            changes.append(Change(path, None, "breaking", "items added"))
        else:
            changes.append(Change(path, None, "warning", "optional property added"))

    # Fields present in both: compare every keyword either side has.
    for path in before.keys() & after.keys():
        a, b = before[path], after[path]
        for key in a.keys() | b.keys():
            old_value = a.get(key, MISSING)
            new_value = b.get(key, MISSING)
            if old_value is MISSING or new_value is MISSING:
                differs = True
            else:
                differs = canonical(old_value) != canonical(new_value)
            if differs:
                changes.append(Change(path, key, *classify(key, old_value, new_value)))

    # The loops above run over sets, whose order is not fixed. Sorting makes
    # the output the same on every run.
    return sorted(changes, key=lambda change: (change.path, change.keyword or ""))
