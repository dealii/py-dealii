#!/usr/bin/env python3
"""Extract the public reference from the installed py-dealii and dealii-ufl wheels."""

import argparse
from enum import Enum
import hashlib
from importlib import import_module, metadata
import inspect
import json
from pathlib import Path
import pkgutil
import re
import subprocess
from typing import get_overloads


SCHEMA = 1
DISTRIBUTIONS = {"runtime": ("py-dealii", "dealii"), "compiler": ("dealii-ufl", "dealii_ufl")}
CAPABILITIES = Path(__file__).resolve().with_name("dimension_capabilities.json")
REVISION = re.compile(r"[0-9a-f]{40}")
# nanobind 2.13 represents an ordinary default as \\0, \\1, ... and an
# explicitly supplied display value as \\=0, \\=1, ... (also used by stubgen).
NATIVE_DEFAULT = re.compile(r"\\(=?)(\d+)")
ADDRESS = re.compile(r"\bat 0x[0-9a-fA-F]+\b")
NATIVE_MODULE = re.compile(r"\bdealii\._native(?:\._pair_\d+_\d+)?\.")


def clean_text(value):
    if ADDRESS.search(value):
        raise ValueError(f"Reference metadata contains a machine-dependent address: {value!r}")
    return NATIVE_MODULE.sub("dealii.", value)


def value_label(value):
    """Use deterministic labels for actual default values and public constants."""
    if isinstance(value, Enum):
        return f"{type(value).__name__}.{value.name}"
    if value is Ellipsis or type(value).__name__ == "_Unset" and repr(value) == "...":
        return "..."
    if value is None or type(value) in (str, bool, int, float):
        return repr(value)
    if type(value) is list:
        return "[" + ", ".join(map(value_label, value)) + "]"
    if type(value) is tuple:
        entries = ", ".join(map(value_label, value))
        return "(" + entries + ("," if len(value) == 1 else "") + ")"
    raise ValueError(f"No stable reference representation for {type(value).__qualname__}")


def python_signature(function, name, *, drop_receiver=False):
    signature = inspect.signature(function)
    parameters = list(signature.parameters.values())
    if drop_receiver:
        parameters = parameters[1:]
    for parameter in parameters:
        if parameter.default is not inspect.Parameter.empty:
            # inspect uses repr() for defaults. Validate it before formatting.
            value_label(parameter.default)
    return clean_text(name + str(signature.replace(parameters=parameters)))


def native_signatures(function, name, *, drop_receiver=False):
    result = []
    for template, doc, defaults in getattr(function, "__nb_signature__", ()):
        if not template.startswith("def ") or "(" not in template:
            raise ValueError(f"Invalid nanobind signature for {name}: {template!r}")
        args = template[template.index("("):]

        def default(match):
            value = (defaults or ())[int(match[2])]
            return value if match[1] else value_label(value)

        args = NATIVE_DEFAULT.sub(default, args)
        if drop_receiver:
            # The verified nanobind receiver is the initial `self` argument.
            args = re.sub(r"^\(self(?:\s*,\s*(?:/\s*,\s*)?)?", "(", args, count=1)
            args = args.replace("(/)", "()")
        result.append({"text": clean_text(name + args), "doc": clean_text(doc or "")})
    return result


def signatures(function, name, *, drop_receiver=False):
    native = native_signatures(function, name, drop_receiver=drop_receiver)
    if native:
        return native
    return [
        {"text": python_signature(overload, name, drop_receiver=drop_receiver), "doc": ""}
        for overload in (get_overloads(function) or (function,))
    ]


def prose(value):
    doc = getattr(value, "__doc__", None)
    return clean_text(inspect.cleandoc(doc)) if doc else ""


def entry(name, value, *, owner=None):
    record = {"name": name, "kind": "function", "doc": prose(value), "signatures": [], "members": []}
    if inspect.isclass(value):
        record["kind"] = "class"
        native = native_signatures(value.__init__, name, drop_receiver=True)
        if native:
            record["signatures"] = [
                {**signature, "text": signature["text"].removesuffix(" -> None")} for signature in native
            ]
        elif inspect.isfunction(value.__init__):
            record["signatures"] = signatures(value, name)
        record["members"] = class_members(value, name)
    elif isinstance(value, property):
        record["kind"] = "property"
        if value.fget:
            native = native_signatures(value.fget, name, drop_receiver=True)
            getter = native or signatures(value.fget, name, drop_receiver=True)
            _, arrow, annotation = getter[0]["text"].partition(" -> ")
            if arrow:
                record["type"] = annotation
            if native:
                record["doc"] = native[0]["doc"]
        record["writable"] = value.fset is not None
    elif isinstance(value, (staticmethod, classmethod)):
        record["kind"] = "method"
        record["signatures"] = signatures(value.__func__, name, drop_receiver=isinstance(value, classmethod))
        if getattr(value.__func__, "__nb_signature__", None):
            record["doc"] = ""
    elif inspect.isroutine(value):
        record["kind"] = "method" if owner else "function"
        record["signatures"] = signatures(value, name, drop_receiver=owner is not None)
        if getattr(value, "__nb_signature__", None):
            record["doc"] = ""
    else:
        record["kind"] = "constant"
        record["doc"] = ""
        record["value"] = value_label(value)
    return record


def class_members(cls, name):
    """Include project-owned inherited methods and statically visible descriptors."""
    if issubclass(cls, Enum):
        return [entry(f"{name}.{member}", value) for member, value in cls.__members__.items()]
    members = {}
    for base in reversed(cls.__mro__):
        if base.__module__.partition(".")[0] not in {"dealii", "dealii_ufl"}:
            continue
        for member, value in vars(base).items():
            if member.startswith("_"):
                continue
            if inspect.isroutine(value) or isinstance(value, (property, staticmethod, classmethod)):
                members[member] = entry(f"{name}.{member}", value, owner=cls)
        for member, annotation in inspect.get_annotations(base).items():
            if member.startswith("_") or member in members:
                continue
            display = annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)
            members[member] = {
                "name": f"{name}.{member}", "kind": "attribute", "doc": "",
                "type": clean_text(display), "signatures": [], "members": [],
            }
    return [members[key] for key in sorted(members)]


def runtime_exports(module, native):
    exports = set(module.__all__)
    exports.update(
        name for name, value in vars(native).items()
        if not name.startswith("_") and getattr(module, name, None) is value
    )
    return exports


def context_members(context, backend):
    def available(value):
        # Dimensions represents unavailable API as a callable error adapter.
        return getattr(value, "__qualname__", "") != "_unavailable.<locals>.call"

    names = set()
    for name in dir(context):
        if name.startswith("_") or name in {"dim", "spacedim", "comm"}:
            continue
        value = getattr(context, name)
        if not available(value):
            continue
        names.add(name)
        if type(value).__name__ == "_OperationNamespace":
            for member in dir(value):
                if member.startswith("_"):
                    continue
                operation = getattr(value, member)
                if name == "GridGenerator" and not hasattr(backend.Triangulation, member):
                    continue
                if callable(operation) and available(operation):
                    names.add(f"{name}.{member}")
    return sorted(names)


def owner_operations(context, backend, available, owners):
    operations = set()
    for owner, members in owners.items():
        if owner not in available:
            continue
        public = inspect.unwrap(getattr(context, owner))
        for member, requirement in members.items():
            # Some Python methods exist on every owner but delegate to a
            # native operation registered on only some dimension pairs.
            if requirement == "native":
                if not hasattr(getattr(backend, owner), member):
                    continue
            elif requirement and requirement.startswith("native:"):
                native_owner, native_member = requirement.removeprefix("native:").split(".", 1)
                if not hasattr(getattr(backend, native_owner, None), native_member):
                    continue
            elif requirement and requirement not in available:
                continue
            if not hasattr(public, member):
                raise ValueError(f"Unknown context member {owner}.{member}")
            operations.add(f"{owner}.{member}")
    return operations


def dimension_capabilities(contexts, data):
    columns = data["columns"]
    known = {operation for context in contexts for operation in context["available"]}
    statuses = {operation: {} for operation in known}
    for context in contexts:
        pair = [context["dim"], context["spacedim"]]
        available = set(context["available"])
        for column in columns:
            if pair == column["pair"]:
                for operation in known:
                    statuses[operation][column["id"]] = "Untested" if operation in available else "Unsupported"

    for evidence in data["evidence"]:
        for operation in evidence["operations"]:
            if operation not in statuses:
                raise ValueError(f"No installed context operation {operation}")
            for column_id in evidence.get("unsupported", []):
                statuses[operation][column_id] = "Unsupported"
            for column_id in evidence.get("tested", []):
                if statuses[operation][column_id] == "Unsupported":
                    raise ValueError(f"Tested operation {operation} is unavailable for {column_id}")
                statuses[operation][column_id] = "Tested"

    for variant, rule in data["variants"].items():
        inherited = statuses[rule["operation"]]
        statuses[variant] = {key: "Unsupported" for key in inherited}
        for key in rule.get("untested", []) + rule.get("tested", []):
            if inherited[key] == "Unsupported":
                raise ValueError(f"Variant {variant} has an unavailable operation for {key}")
            statuses[variant][key] = "Tested" if key in rule.get("tested", []) else "Untested"

    # A missing specialization has no installed capability. Keep its column
    # so the table retains the same meaning for partial wheel builds.
    keys = [column["id"] for column in columns]
    return {
        "columns": [column["label"] for column in columns],
        "operations": [
            {"name": operation, "status": [by_column.get(key, "Unsupported") for key in keys]}
            for operation, by_column in sorted(statuses.items())
        ],
    }


def describe_runtime(module):
    native = import_module("dealii._native")
    names = runtime_exports(module, native)
    exports = [entry(f"dealii.{name}", getattr(module, name)) for name in sorted(names)]
    data = json.loads(CAPABILITIES.read_text(encoding="utf-8"))
    planar = module.Dimensions(2)
    dimension_entry = next(symbol for symbol in exports if symbol["name"] == "dealii.Dimensions")
    context_only = set(context_members(planar, native)) - names
    dimension_entry["members"].extend(
        entry(f"dealii.Dimensions.{name}", getattr(planar, name))
        for name in sorted(context_only) if "." not in name
    )
    evaluators = ("FEValues", "FEFaceValues", "FESubfaceValues")
    for symbol in exports:
        name = symbol["name"].split(".")[-1]
        if name in evaluators:
            symbol["members"] = class_members(getattr(native, f"_{name}"), symbol["name"])
    contexts = []
    for dim in range(1, 4):
        for spacedim in range(dim, 4):
            context = module.Dimensions(dim, spacedim)
            backend = native._for_dimensions(dim, spacedim)
            if backend is not None:
                available = set(context_members(context, backend))
                available |= owner_operations(context, backend, available, data["owners"])
                for name in evaluators:
                    if name in available:
                        available.update(member["name"] for member in class_members(getattr(backend, f"_{name}"), name))
                contexts.append({"dim": dim, "spacedim": spacedim, "available": sorted(available)})
    return {"modules": [{"name": module.__name__, "doc": prose(module), "exports": exports}],
            "contexts": contexts, "capabilities": dimension_capabilities(contexts, data)}


def describe_compiler(module):
    # The standalone compiler declares its supported symbols in public
    # subpackages. Files without __all__ are implementation modules.
    candidates = [module]
    for candidate in pkgutil.iter_modules(module.__path__, f"{module.__name__}."):
        if candidate.ispkg and not candidate.name.rpartition(".")[2].startswith("_"):
            candidates.append(import_module(candidate.name))
    return {"modules": [
        {"name": namespace.__name__, "doc": prose(namespace), "exports": [
            entry(f"{namespace.__name__}.{name}", getattr(namespace, name))
            for name in sorted(namespace.__all__)
        ]}
        for namespace in candidates if getattr(namespace, "__all__", ())
    ], "contexts": []}


def extract(kind, revision):
    name, module_name = DISTRIBUTIONS[kind]
    distribution = metadata.distribution(name)
    module = import_module(module_name)
    location = Path(module.__file__).resolve()
    if not location.is_relative_to(Path(distribution.locate_file("")).resolve()):
        raise ValueError(f"{module_name} must be imported from the installed {name} wheel")
    description = describe_runtime(module) if kind == "runtime" else describe_compiler(module)
    return {"schema": SCHEMA, "revision": revision, "kind": kind,
            "distribution": name, "version": distribution.version, **description}


def write_artifact(directory, artifact):
    document = json.dumps(artifact, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(document.encode()).hexdigest()
    envelope = json.dumps({"sha256": digest, "document": document}, ensure_ascii=False)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{artifact['kind']}.json").write_text(envelope + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", choices=("all", *DISTRIBUTIONS), default="all")
    parser.add_argument("--revision", help="Git revision used to build the installed wheels")
    parser.add_argument("--output", type=Path, default=Path("build/api-reference"))
    args = parser.parse_args()
    revision = args.revision or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not REVISION.fullmatch(revision):
        parser.error("--revision must be a full Git commit SHA")
    kinds = DISTRIBUTIONS if args.package == "all" else (args.package,)
    for kind in kinds:
        write_artifact(args.output, extract(kind, revision))


if __name__ == "__main__":
    main()
