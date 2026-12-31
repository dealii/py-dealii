"""Normalize and combine GitHub Actions verification evidence without loading a runtime."""

import argparse
import json
import math
from pathlib import Path
import re
from xml.etree import ElementTree

from jsonschema import Draft7Validator, FormatChecker


SCHEMA = Path(__file__).with_name("verification-evidence.schema.json")
VALIDATOR = Draft7Validator(json.loads(SCHEMA.read_text()), format_checker=FormatChecker())
NON_EXECUTED = {"skipped", "deselected", "missing", "cancelled"}
METRIC_FIELDS = ("actual", "expected", "atol", "rtol")
ABSOLUTE_PATH = re.compile(r"(?<![\w/])(?:/[A-Za-z_.][^\s'\"]*|[A-Za-z]:[\\/][^\s'\"]*)")
CONTROL = re.compile(r"[\x00-\x1f\x7f]")
HTML = re.compile(r"<[^>]*>")


def unique_pairs(values):
    result = {}
    for key, value in values:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read_json(path):
    def nonfinite(value):
        raise ValueError(f"non-finite number {value}")

    return json.loads(path.read_bytes(), object_pairs_hook=unique_pairs, parse_constant=nonfinite)


def case_key(case):
    return case["environment"], case["id"]


def measurement_key(record):
    return record["environment"], record["case_id"], record["name"]


def code_key(record):
    return record["environment"], record["language"], record["tool"], record["kind"]


def indexed(rows, key, label):
    result = {}
    for row in rows:
        identity = key(row)
        if identity in result:
            raise ValueError(f"duplicate {label}: {identity}")
        result[identity] = row
    return result


def safe_text(value):
    if ABSOLUTE_PATH.search(value) or CONTROL.search(value) or "<" in value or ">" in value:
        raise ValueError("evidence text contains an absolute path, HTML, or control characters")


def reason_text(message, default):
    message = (message or "").splitlines()
    message = CONTROL.sub(" ", message[0] if message else "")
    message = ABSOLUTE_PATH.sub("[path]", HTML.sub("", message))
    return " ".join(message.replace("<", "").replace(">", "").split())[:512] or default


def validate_source(source, run):
    expected = f"https://github.com/{run['repository']}/actions/runs/{run['id']}/job/{source['job_id']}"
    if source["url"] != expected:
        raise ValueError("record source does not identify a job in this run")


def summarize(cases, measurements, code):
    eligible = [case for case in cases if case["outcome"] != "deselected"]
    expected = {(case["environment"], case["id"], name)
                for case in eligible for name in case["expected_measurements"]}
    received = set(map(measurement_key, measurements))
    return {
        "execution": {"executed": sum(case["attempted"] for case in eligible), "eligible": len(eligible)},
        "measurements": {
            "expected": len(expected), "received": len(received), "matched": len(expected & received),
            "missing": [{"environment": environment, "case_id": case_id, "name": name}
                        for environment, case_id, name in sorted(expected - received)],
        },
        "code": code,
    }


def require_finite(record):
    for value in record.values():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("non-finite measurement or timing")


def validate(evidence, *, fragment=False):
    error = next(VALIDATOR.iter_errors(evidence), None)
    if error is not None:
        raise ValueError(f"invalid evidence at {error.json_path}: {error.message}")
    run = evidence["run"]
    safe_text(run["scope"]["selector"])
    environments = indexed(evidence["environments"], lambda item: item["id"], "environment")
    for environment in environments.values():
        for version in environment["toolchain"].values():
            safe_text(version)
    cases = indexed(evidence["cases"], case_key, "case")
    if not fragment and run["scope"]["kind"] == "complete" and not cases:
        raise ValueError("a complete run requires a nonempty case inventory")
    measurements = indexed(evidence["measurements"], measurement_key, "measurement")
    code = indexed(evidence["coverage"]["code"], code_key, "code coverage")
    for record in [*cases.values(), *measurements.values(), *code.values()]:
        if record["environment"] not in environments:
            raise ValueError("record uses an unknown environment")
        validate_source(record["source"], run)
    for case in cases.values():
        safe_text(case["id"])
        require_finite(case["timings"])
        for name in case["expected_measurements"]:
            safe_text(name)
        if case["reason"] is not None:
            safe_text(case["reason"])
        if (case["outcome"] == "passed") != (case["reason"] is None):
            raise ValueError("a non-passing case requires a reason")
        if case["attempted"] and case["outcome"] in NON_EXECUTED:
            raise ValueError("non-executed case marked as attempted")
        if case["outcome"] == "passed" and not case["attempted"]:
            raise ValueError("passing case has no execution")
    for measurement in measurements.values():
        safe_text(measurement["name"])
        safe_text(measurement["case_id"])
        safe_text(measurement["reference"]["id"])
        if measurement["unit"] is not None:
            safe_text(measurement["unit"])
        key = measurement_key(measurement)[:2]
        case = cases.get(key)
        if case is None and not fragment:
            raise ValueError(f"measurement lacks a case: {key}")
        if case is not None and not case["attempted"]:
            raise ValueError(f"measurement belongs to a non-executed case: {key}")
        require_finite(measurement)
        if sequence := measurement.get("sequence"):
            indices = [sample["index"] for sample in sequence]
            if indices != sorted(set(indices)):
                raise ValueError("measurement sequence indices must increase")
            for sample in sequence:
                require_finite(sample)
            if any(sequence[-1][field] != measurement[field] for field in METRIC_FIELDS):
                raise ValueError("measurement does not match the final sequence sample")
    for record in code.values():
        safe_text(record["tool"])
        safe_text(record["language"])
        if record["revision"] != run["revision"] or record["covered"] > record["total"]:
            raise ValueError("code coverage has a mismatched revision or impossible counts")
    coverage = summarize(evidence["cases"], evidence["measurements"], evidence["coverage"]["code"])
    if coverage != evidence["coverage"]:
        raise ValueError("reported evidence totals do not match the recorded cases and quantities")
    return evidence


def assemble(run, environments, cases=(), measurements=(), code=(), *, fragment=False):
    cases = sorted(cases, key=case_key)
    measurements = sorted(measurements, key=measurement_key)
    code = sorted(code, key=code_key)
    output = {"schema_version": 1, "run": run,
              "environments": sorted(environments, key=lambda item: item["id"]),
              "cases": cases, "measurements": measurements,
              "coverage": summarize(cases, measurements, code)}
    return validate(output, fragment=fragment)


def reconcile(fragments):
    if not fragments:
        raise ValueError("provide at least one evidence fragment")
    run = fragments[0]["run"]
    environments, cases, measurements, code = {}, [], [], []
    for fragment in fragments:
        validate(fragment, fragment=True)
        if fragment["run"] != run:
            raise ValueError("cannot combine different runs, revisions, attempts, or scopes")
        for environment in fragment["environments"]:
            prior = environments.setdefault(environment["id"], environment)
            if prior != environment:
                raise ValueError(f"mismatched environment {environment['id']}")
        cases.extend(fragment["cases"])
        measurements.extend(fragment["measurements"])
        code.extend(fragment["coverage"]["code"])
    return assemble(run, environments.values(), cases, measurements, code)


def read_junit(path):
    data = path.read_bytes()
    if b"<!DOCTYPE" in data.upper():
        raise ValueError("JUnit XML must not declare entities")
    root = ElementTree.fromstring(data)
    if root.tag not in {"testsuite", "testsuites"}:
        raise ValueError("expected a JUnit testsuite")
    return list(root.iter("testcase"))


def junit_id(testcase):
    return "::".join(filter(None, (testcase.get("classname"), testcase.get("name"))))


def outcome_for(testcase, properties):
    native = properties.get("native_status")
    phase = properties.get("native_phase", "execution")
    if phase not in {"build", "execution"}:
        raise ValueError("unrecognized native test phase")
    notes = {
        "timeout": ("timed_out", f"Native {phase} timed out"),
        "unavailable": ("errored", f"Native {phase} command was unavailable"),
        "failed": ("failed", f"Native {phase} failed"),
        "skipped": ("skipped", "Native case skipped by CTest"),
    }
    if native in notes:
        outcome, reason = notes[native]
        return outcome, reason, phase == "execution" and outcome != "skipped"
    if native not in {None, "passed"}:
        raise ValueError("unrecognized native test outcome")
    for tag, outcome in (("skipped", "skipped"), ("error", "errored"), ("failure", "failed")):
        result = testcase.find(tag)
        if result is not None:
            return outcome, reason_text(result.get("message"), f"Runner reported {outcome}"), tag != "skipped"
    return "passed", None, True


def case_from_junit(context, testcase, spec):
    properties = {prop.attrib["name"]: prop.get("value", "") for prop in testcase.findall("properties/property")}
    outcome, reason, attempted = outcome_for(testcase, properties)
    seconds = properties.get("native_duration_seconds", testcase.get("time")) if attempted else None
    if "native_suite" in properties:
        spec = {"suite": properties["native_suite"], **spec}
    if "native_build_duration_seconds" in properties:
        spec = {**spec, "build_seconds": float(properties["native_build_duration_seconds"])}
    return case_record(context, spec, outcome, reason, attempted, float(seconds) if seconds else None)


def case_record(context, spec, outcome, reason, attempted=False, duration=None):
    labels = {key: spec[key] for key in ("feature", "tutorial") if key in spec}
    expected = spec.get("expected_measurements", [])
    if not isinstance(expected, list):
        raise ValueError("expected measurements must be a list of names")
    return {
        "id": spec["id"], "environment": context["environment"]["id"],
        "suite": spec.get("suite", context["suite"]), **labels,
        "outcome": outcome, "reason": reason, "attempted": attempted,
        "expected_measurements": sorted(expected),
        "timings": {"build_seconds": spec.get("build_seconds"), "execution_seconds": duration},
        "source": context["source"],
    }


def ingest_junit(context, reports, *, identify=junit_id):
    planned = indexed(context["cases"], lambda case: case["id"], "inventory case")
    if context["run"]["scope"]["kind"] == "complete" and not planned:
        raise ValueError("a complete run requires a nonempty case inventory")
    if any(type(case.get("selected", True)) is not bool for case in planned.values()):
        raise ValueError("inventory selection must be boolean")
    observed = indexed((test for path in reports for test in read_junit(path)), identify, "JUnit case")
    unexpected = set(observed) - set(planned)
    if unexpected:
        raise ValueError(f"JUnit reported {len(unexpected)} case(s) outside the inventory")
    cases = []
    for identifier in sorted(set(observed) | set(planned)):
        spec = planned.get(identifier, {"id": identifier})
        if spec.get("selected", True) is False:
            if identifier in observed:
                raise ValueError("deselected case appears in the JUnit output")
            reason = reason_text(spec.get("selection_reason"), "Outside this selection")
            cases.append(case_record(context, spec, "deselected", reason))
        elif identifier in observed:
            cases.append(case_from_junit(context, observed[identifier], spec))
        else:
            status = context.get("job_outcome")
            if status not in {"cancelled", "timed_out"}:
                status = "missing"
            reason = {"missing": "No case result was reported", "cancelled": "Job cancelled before reporting",
                      "timed_out": "Job timed out before reporting"}[status]
            cases.append(case_record(context, spec, status, reason_text(context.get("job_reason"), reason)))
    return assemble(context["run"], [context["environment"]], cases)


def step7_measurements(context, case_id, actual, reference):
    from_sha = reference["source_commit"]
    if reference.get("schema_version") != 1 or not re.fullmatch(r"[a-f0-9]{40}", from_sha):
        raise ValueError("invalid Step-7 reference provenance")
    studies = actual["studies"]
    if set(studies) != set(reference["studies"]):
        raise ValueError("Step-7 studies differ from the reference")
    records = []
    for label, rows in studies.items():
        expected = reference["studies"][label]
        if not rows or len(rows) > len(expected):
            raise ValueError(f"invalid Step-7 study length: {label}")
        for norm, index in (("L2", 0), ("H1_seminorm", 1), ("Linfty", 2)):
            samples = []
            for row, baseline in zip(rows, expected[:len(rows)], strict=True):
                if row["cycle"] != baseline["cycle"]:
                    raise ValueError(f"mismatched Step-7 cycle: {label}")
                same_mesh = row["mesh_sha256"] == baseline["mesh_sha256"]
                samples.append({"index": row["cycle"], "cells": row["cells"],
                                "actual": row["cpp_precision"][index], "expected": baseline["errors"][index],
                                "atol": 1e-10 if same_mesh else 0.0, "rtol": 2e-6 if same_mesh else 0.18})
            records.append({
                "case_id": case_id, "environment": context["environment"]["id"], "name": f"{label} {norm}",
                "reference": {"type": "independent_cpp", "id": f"deal.II Step-7 at {from_sha}"},
                "unit": None, **{field: samples[-1][field] for field in METRIC_FIELDS},
                "sequence": samples, "source": context["source"],
            })
    return assemble(context["run"], [context["environment"]], measurements=records, fragment=True)


def code_coverage(context, metrics):
    if not isinstance(metrics, list):
        raise ValueError("code coverage metrics must be a list")
    records = [{**metric, "environment": context["environment"]["id"], "source": context["source"]}
               for metric in metrics]
    return assemble(context["run"], [context["environment"]], code=records, fragment=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    junit = commands.add_parser("junit", help="convert JUnit XML and the selected case inventory")
    junit.add_argument("--metadata", type=Path, required=True)
    junit.add_argument("--junit", type=Path, action="append", default=[])
    step7 = commands.add_parser("step7", help="normalize Step-7 convergence quantities")
    step7.add_argument("--metadata", type=Path, required=True)
    step7.add_argument("--case-id", required=True)
    step7.add_argument("--actual", type=Path, required=True)
    step7.add_argument("--reference", type=Path, required=True)
    coverage = commands.add_parser("code", help="attach explicit instrumented line or branch counts")
    coverage.add_argument("--metadata", type=Path, required=True)
    coverage.add_argument("--metrics", type=Path, required=True)
    merge = commands.add_parser("merge", help="join independent fragments of the same evidence run")
    merge.add_argument("fragments", type=Path, nargs="+")
    check = commands.add_parser("validate", help="validate a complete evidence document")
    check.add_argument("evidence", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "junit":
            evidence = ingest_junit(read_json(args.metadata), args.junit)
        elif args.command == "step7":
            evidence = step7_measurements(read_json(args.metadata), args.case_id,
                                          read_json(args.actual), read_json(args.reference))
        elif args.command == "code":
            evidence = code_coverage(read_json(args.metadata), read_json(args.metrics))
        elif args.command == "merge":
            evidence = reconcile([read_json(path) for path in args.fragments])
        else:
            evidence = validate(read_json(args.evidence))
        contents = json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False) + "\n"
        if args.output is None:
            print(contents, end="")
        else:
            args.output.write_text(contents, encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError, ElementTree.ParseError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
