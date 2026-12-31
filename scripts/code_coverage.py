"""Normalize independently instrumented Python and GCC coverage for CI evidence."""

import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
from importlib.util import find_spec
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys


PYTHON_ROOTS = {
    "dealii_ufl": "compiler/src/dealii_ufl",
    "dealii": "runtime/python/dealii",
}
CPP_ROOT = "runtime/cpp"
CPP_SUFFIXES = {".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".ipp", ".tcc"}
ROOTS = (*PYTHON_ROOTS.values(), CPP_ROOT)
SHA = re.compile(r"[0-9a-f]{40}")
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
EXCLUSIONS = (
    "Tests, examples and generated JIT sources",
    "Third-party and vendored code, generated bindings and build files",
    "C++ lines without executable GCC counters and Python lines excluded by coverage.py",
)


def unique_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_pairs)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True)


def source_info(path):
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "lines": len(data.splitlines())}


def source_manifest(root, revision):
    if not SHA.fullmatch(revision) or git(root, "rev-parse", "HEAD").strip() != revision:
        raise ValueError("coverage checkout revision does not match the requested SHA")
    files = {}
    for name in git(root, "ls-files", "-z", "--", *ROOTS).split("\0"):
        suffix = PurePosixPath(name).suffix
        python = any(name.startswith(prefix + "/") for prefix in PYTHON_ROOTS.values())
        if (python and suffix == ".py") or (name.startswith(CPP_ROOT + "/") and suffix in CPP_SUFFIXES):
            if (root / name).is_symlink():
                raise ValueError(f"coverage source is a symlink: {name}")
            files[name] = source_info(root / name)
    if not files:
        raise ValueError("coverage sources are empty")
    return {"revision": revision, "files": files}


def matched_source(path, name, manifest):
    if manifest["files"].get(name) != source_info(path):
        raise ValueError(f"installed or compiled source differs from checkout: {name}")


def lines(values, source):
    if not isinstance(values, list) or any(
        type(line) is not int or line < 1 or line > source["lines"] for line in values
    ):
        raise ValueError("invalid coverage line index")
    result = set(values)
    if len(result) != len(values):
        raise ValueError("duplicate coverage line index")
    return result


def file_record(eligible, covered):
    if not covered <= eligible:
        raise ValueError("covered lines exceed eligible lines")
    return {"eligible": sorted(eligible), "covered": sorted(covered)}


def python_locations():
    locations = {}
    for name in PYTHON_ROOTS:
        spec = find_spec(name)
        if spec is None or spec.origin is None:
            raise ValueError(f"coverage package was not installed: {name}")
        locations[name] = Path(spec.origin).resolve().parent
    return locations


def python_coverage(report, manifest, locations, cwd):
    records = {}
    checkout_files = manifest["files"]
    for filename, item in report["files"].items():
        path = (cwd / filename).resolve()
        name = None
        for package, location in locations.items():
            if path.is_relative_to(location):
                name = f"{PYTHON_ROOTS[package]}/{path.relative_to(location).as_posix()}"
                break
        if name is None or name not in checkout_files or name in records:
            raise ValueError(f"incompatible Python coverage path: {filename}")
        matched_source(path, name, manifest)
        source = checkout_files[name]
        excluded = lines(item["excluded_lines"], source)
        covered = lines(item["executed_lines"], source) - excluded
        missing = lines(item["missing_lines"], source)
        if covered & missing or missing & excluded:
            raise ValueError(f"inconsistent Python coverage counters for {name}")
        eligible = covered | missing
        summary = item["summary"]
        if (summary["num_statements"], summary["covered_lines"], summary["missing_lines"]) != (
            len(eligible), len(covered), len(missing)
        ):
            raise ValueError(f"Python coverage summary disagrees with source lines for {name}")
        records[name] = file_record(eligible, covered)
    expected = {name for name in checkout_files if any(name.startswith(root + "/") for root in PYTHON_ROOTS.values())}
    if expected != set(records):
        raise ValueError(f"Python coverage is missing packaged source: {sorted(expected - records.keys())[:3]}")
    return records


def gcc_coverage(documents, manifest, checkout):
    records = {}
    for document in documents:
        compile_dir = Path(document["current_working_directory"])
        for item in document["files"]:
            source_path = (compile_dir / item["file"]).resolve()
            if not source_path.is_relative_to(checkout):
                continue
            name = source_path.relative_to(checkout).as_posix()
            if name not in manifest["files"] or not name.startswith(CPP_ROOT + "/"):
                continue
            matched_source(source_path, name, manifest)
            maximum = manifest["files"][name]["lines"]
            eligible, covered = records.setdefault(name, (set(), set()))
            for counter in item["lines"]:
                line, hits = counter["line_number"], counter["count"]
                if type(line) is not int or not 1 <= line <= maximum or type(hits) is not int or hits < 0:
                    raise ValueError(f"invalid GCC coverage counter for {name}")
                eligible.add(line)
                if hits:
                    covered.add(line)
    return {name: file_record(eligible, covered) for name, (eligible, covered) in records.items()}


def gcc_reports(build, gcov):
    notes = sorted(build.rglob("*.gcno"))
    counters = list(build.rglob("*.gcda"))
    if not notes or not any("_native.dir" in path.parts for path in counters):
        raise ValueError("GCC notes or instrumented binding counters are missing")
    if any(not counter.with_suffix(".gcno").is_file() for counter in counters):
        raise ValueError("GCC counters do not have matching notes")
    for article in notes:
        result = subprocess.run([gcov, "--json-format", "--stdout", str(article)],
                                capture_output=True, text=True, check=True)
        for error in result.stderr.splitlines():
            if not (error.endswith(":cannot open data file, assuming not executed")
                    or error.endswith(": cannot open data file, assuming not executed")):
                raise ValueError(f"GCC rejected counters for {article.name}: {error}")
        document = json.loads(result.stdout)
        if not document["gcc_version"] or not isinstance(document["files"], list):
            raise ValueError("malformed GCC coverage report")
        yield document


def package_of(name):
    for package, prefix in PYTHON_ROOTS.items():
        if name.startswith(prefix + "/"):
            return package
    if name.startswith(CPP_ROOT + "/"):
        return "runtime-cpp"
    raise ValueError(f"coverage file is outside project source: {name}")


def totals(records):
    return {"covered": sum(len(item["covered"]) for item in records),
            "total": sum(len(item["eligible"]) for item in records)}


def packages(files):
    return {package: totals([item for name, item in files.items() if package_of(name) == package])
            for package in sorted({package_of(name) for name in files})}


def validate_measurement(report, manifest, language):
    if not isinstance(report, dict) or not isinstance(report.get("files"), dict):
        raise ValueError("coverage counters are missing or malformed")
    if report["revision"] != manifest["revision"] or report["language"] != language:
        raise ValueError("coverage report has the wrong revision or language")
    if not isinstance(report["tool"], str) or not report["tool"].strip():
        raise ValueError("coverage tool version is missing")
    if language == "python" and set(packages(report["files"])) != set(PYTHON_ROOTS):
        raise ValueError("coverage does not account for both Python packages")
    if language == "cpp" and set(packages(report["files"])) != {"runtime-cpp"}:
        raise ValueError("coverage report contains incompatible C++ source paths")
    for name, record in report["files"].items():
        source = manifest["files"][name]
        file_record(lines(record["eligible"], source), lines(record["covered"], source))
    if not totals(report["files"].values())["total"]:
        raise ValueError("coverage has no eligible executable lines")
    return report


def hunk_lines(diff):
    changed = ({}, {})
    paths = (None, None)
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            paths = (None, None)
        elif line.startswith("--- a/"):
            paths = (line[6:], paths[1])
        elif line.startswith("+++ b/"):
            paths = (paths[0], line[6:])
        elif match := HUNK.match(line):
            for side, (start, count) in enumerate((match.groups()[:2], match.groups()[2:])):
                if paths[side] is not None:
                    start = int(start)
                    changed[side].setdefault(paths[side], set()).update(range(start, start + int(count or 1)))
    return changed


def changed_counts(files, changed):
    selected = []
    for name, numbers in changed.items():
        if name in files:
            record = files[name]
            selected.append(file_record(numbers.intersection(record["eligible"]),
                                        numbers.intersection(record["covered"])))
    return totals(selected)


def trusted_baseline(report, latest, base, candidate, digest):
    if not isinstance(report, dict) or not isinstance(latest, dict):
        raise ValueError("coverage baseline metadata is malformed")
    if (latest.get("head_branch") != "main" or latest.get("event") not in {"push", "workflow_dispatch"}
            or (latest.get("head_repository") or {}).get("full_name") != "dealii/py-dealii"):
        raise ValueError("coverage baseline did not come from upstream main")
    if latest.get("status") != "completed" or latest.get("conclusion") != "success":
        raise ValueError("latest trusted baseline run did not pass")
    if (report.get("status") != "reported" or not report.get("trusted")
            or report["revision"] != base or latest.get("head_sha") != base
            or report["run_id"] != latest.get("id") or report["attempt"] != latest.get("run_attempt")):
        raise ValueError("baseline coverage artifact is stale or untrusted")
    if (report["language"] != candidate["language"] or report["tool"] != candidate["tool"]
            or report["image_digest"] != digest or report["workload"] != "full"
            or report["schema_version"] != 1):
        raise ValueError("baseline coverage instrumentation is incompatible")
    if report["totals"] != totals(report["files"].values()) or not report["totals"]["total"]:
        raise ValueError("baseline coverage counters are invalid")
    return report


def percentage(counts):
    return f"{100 * counts['covered'] / counts['total']:.1f}%" if counts["total"] else "no eligible lines"


def recipe(scope, git_root, baseline_path, latest_path, base, digest):
    if not base:
        return None
    diff = git(git_root, "diff", "--no-renames", "--no-ext-diff", "--no-color", "--unified=0",
               base, scope["revision"], "--", *ROOTS)
    old, new = hunk_lines(diff)
    result = {"candidate": changed_counts(scope["files"], new), "base": None, "reason": None}
    try:
        baseline = trusted_baseline(read_json(baseline_path), read_json(latest_path), base, scope, digest)
        validate_measurement(baseline, git_manifest_at(git_root, base, baseline["files"]), scope["language"])
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
        result["reason"] = str(error) if not isinstance(error, FileNotFoundError) else "No compatible trusted baseline artifact."
    else:
        result["base"] = changed_counts(baseline["files"], old)
        baseline_total, current_total = baseline["totals"], totals(scope["files"].values())
        result["overall_delta_pp"] = round(
            100 * (current_total["covered"] / current_total["total"]
                   - baseline_total["covered"] / baseline_total["total"]), 2)
    return result


def git_manifest_at(root, revision, files):
    result = {}
    for name in files:
        if PurePosixPath(name).is_absolute() or ".." in PurePosixPath(name).parts:
            raise ValueError("unsafe baseline coverage path")
        content = subprocess.check_output(["git", "-C", str(root), "show", f"{revision}:{name}"])
        result[name] = {"lines": len(content.splitlines())}
    return {"revision": revision, "files": result}


def source_report(path, report, repository):
    heading = f'{report["language"].upper()} code coverage'
    root = f'https://github.com/{repository}/blob/{report["revision"]}'
    rows = []
    for name, item in sorted(report.get("files", {}).items()):
        count = totals([item])
        label = f'<a href="{escape(root + "/" + name, quote=True)}">{escape(name)}</a>'
        missing = sorted(set(item["eligible"]) - set(item["covered"]))
        rows.append(f"<tr><td>{label}</td><td>{count['covered']}/{count['total']}</td>"
                    f"<td>{escape(', '.join(map(str, missing)))}</td></tr>")
    path.write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width">'
        f"<title>{heading}</title><h1>{heading}</h1>"
        f"<p>Revision {escape(report['revision'])}</p>"
        f"<p>{escape(report.get('diagnostic', report['status']))}</p>"
        "<table><thead><tr><th>Source file</th><th>Covered lines</th><th>Uncovered line numbers</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></html>\n", encoding="utf-8",
    )


def publish(args):
    from verification_evidence import assemble

    revision = os.environ["GITHUB_SHA"]
    repository = os.environ["GITHUB_REPOSITORY"]
    run_id = int(os.environ["GITHUB_RUN_ID"])
    attempt = int(os.environ["GITHUB_RUN_ATTEMPT"])
    trusted = (repository == "dealii/py-dealii" and os.environ["GITHUB_REF"] == "refs/heads/main"
               and os.environ["GITHUB_EVENT_NAME"] in {"push", "workflow_dispatch"})
    digest = args.image.split("@")[-1] if args.image else None
    if digest and not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
        digest = None
    source = {"job_id": args.job_id, "url": f"https://github.com/{repository}/actions/runs/{run_id}/job/{args.job_id}"}
    result = {
        "schema_version": 1, "revision": revision, "language": args.language, "run_id": run_id,
        "attempt": attempt, "source": source, "trusted": trusted, "image_digest": digest,
        "workload": args.workload, "exclusions": EXCLUSIONS,
    }
    try:
        if args.outcome != "success" or not digest:
            raise ValueError("instrumented execution failed or its pinned dependency image is missing")
        manifest = read_json(args.manifest)
        if manifest["revision"] != revision:
            raise ValueError("coverage source manifest has the wrong revision")
        raw = validate_measurement(read_json(args.raw), manifest, args.language)
        result.update(status="reported", tool=raw["tool"], timing=raw["timing"], files=raw["files"],
                      packages=packages(raw["files"]), totals=totals(raw["files"].values()),
                      comparison=recipe(raw, args.checkout, args.baseline, args.latest, args.base, digest))
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
        result.update(status="measurement-error", diagnostic=str(error))
    run = {"repository": repository, "revision": revision, "id": run_id, "attempt": attempt,
           "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
           "scope": {"kind": "partial", "selector": f"{args.language} code coverage ({args.workload})"}}
    environments, code = [], []
    if result["status"] == "reported":
        for package, counters in result["packages"].items():
            environments.append({"id": package, "toolchain": {"coverage": result["tool"]}, "image_digest": digest})
            code.append({"environment": package, "language": "c++" if args.language == "cpp" else "python",
                         "tool": result["tool"], "kind": "lines", "revision": revision, "source": source, **counters})
    evidence = assemble(run, environments, code=code, fragment=True)
    label = percentage(result["totals"]) if result["status"] == "reported" else "measurement error"
    write_json(args.output / "measurement.json", result)
    write_json(args.output / "evidence.json", evidence)
    write_json(args.output / "badge.json", {**{key: result[key] for key in
                                              ("revision", "language", "run_id", "attempt", "trusted", "status")},
                                           "message": label})
    source_report(args.output / "source.html", result, repository)
    print(f"## {args.language.upper()} line coverage\n")
    print(f"Revision `{revision}` · {args.workload}")
    if result["status"] != "reported":
        print(f"\nMeasurement error. {result['diagnostic']}")
        return 1
    print(f"\n{result['totals']['covered']} of {result['totals']['total']} lines covered ({label}).")
    for package, counters in result["packages"].items():
        print(f"- `{package}` · {counters['covered']} of {counters['total']} ({percentage(counters)})")
    if comparison := result["comparison"]:
        current = comparison["candidate"]
        print(f"\nChanged lines · {current['covered']} of {current['total']} covered ({percentage(current)}).")
        if comparison["base"] is None:
            print(f"\nBaseline unavailable. {comparison['reason']}")
        else:
            base = comparison["base"]
            delta = comparison["overall_delta_pp"]
            print(f"\nBase lines replaced or removed · {base['covered']} of {base['total']} covered.")
            if current["total"] and base["total"]:
                change = 100 * (current["covered"] / current["total"] - base["covered"] / base["total"])
                print(f"\nChanged-line coverage difference · {change:+.2f} percentage points.")
            if args.workload == "full":
                print(f"\nOverall change · {delta:+.2f} percentage points.")
            else:
                print("\nThe PR pilot and trusted baseline run different suites, so their overall scores are not comparable.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    manifest = commands.add_parser("manifest")
    manifest.add_argument("--checkout", type=Path, default=Path.cwd())
    manifest.add_argument("--revision", required=True)
    manifest.add_argument("--output", type=Path, required=True)
    for name in ("python", "cpp"):
        collect = commands.add_parser(name)
        collect.add_argument("--manifest", type=Path, required=True)
        collect.add_argument("--output", type=Path, required=True)
        collect.add_argument("--input", type=Path, required=True)
        collect.add_argument("--build-seconds", type=int, required=True)
        collect.add_argument("--test-seconds", type=int, required=True)
        if name == "cpp":
            collect.add_argument("--checkout-copy", type=Path, required=True)
            collect.add_argument("--gcov", required=True)
    final = commands.add_parser("publish")
    final.add_argument("--manifest", type=Path, required=True)
    final.add_argument("--raw", type=Path, required=True)
    final.add_argument("--output", type=Path, required=True)
    final.add_argument("--checkout", type=Path, default=Path.cwd())
    final.add_argument("--job-id", type=int, required=True)
    final.add_argument("--image", default="")
    final.add_argument("--language", choices=("python", "cpp"), required=True)
    final.add_argument("--workload", choices=("full", "affected", "pilot"), required=True)
    final.add_argument("--outcome", required=True)
    final.add_argument("--base")
    final.add_argument("--baseline", type=Path, default=Path("missing-baseline.json"))
    final.add_argument("--latest", type=Path, default=Path("missing-run.json"))
    args = parser.parse_args()
    try:
        if args.action == "publish":
            return publish(args)
        if args.action == "manifest":
            write_json(args.output, source_manifest(args.checkout, args.revision))
        else:
            manifest = read_json(args.manifest)
            if args.action == "python":
                report = read_json(args.input)
                tool = "coverage.py " + report["meta"]["version"]
                files = python_coverage(report, manifest, python_locations(), Path.cwd())
            else:
                version = subprocess.check_output([args.gcov, "--version"], text=True).splitlines()[0]
                tool = version.split("Copyright")[0].strip()
                files = gcc_coverage(gcc_reports(args.input, args.gcov), manifest, args.checkout_copy.resolve())
            result = {"revision": manifest["revision"], "language": args.action, "tool": tool, "files": files,
                      "timing": {"build_seconds": args.build_seconds, "test_seconds": args.test_seconds}}
            write_json(args.output, validate_measurement(result, manifest, args.action))
    except (OSError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
