"""Normalize trusted analytical and Step-6 outputs for numerical verification."""

import argparse
import json
import math
from pathlib import Path

from verification_evidence import METRIC_FIELDS, assemble, read_json, validate


POISSON = "poisson-full-reference"
STEP6 = "step6-full-reference"
STEP6_MODES = ("loops", "numpy", "local-ufl", "global-ufl")


def observation(case, name, reference, samples):
    return {
        "case_id": case["id"],
        "environment": case["environment"],
        "name": name,
        "reference": reference,
        "unit": "dimensionless",
        **{field: samples[-1][field] for field in METRIC_FIELDS},
        "sequence": samples,
        "source": case["source"],
    }


def poisson_measurements(case, result):
    if result["solve_quadrature"] != 4:
        raise ValueError("unexpected quadrature in Poisson evidence")
    rows = [row for row in result["results"]
            if (row["mesh"], row["degree"], row["problem"]) == ("quadrilateral", 1, "polynomial")]
    if [row["n"] for row in rows] != [8, 16, 32]:
        raise ValueError("Poisson evidence requires the 8, 16 and 32 subdivisions")
    if any(row["error_quadrature"] != [5, 7] for row in rows):
        raise ValueError("unexpected error quadrature in Poisson evidence")
    reference = {"type": "analytical", "id": "u(x,y) = x(1-x)y(1-y)"}
    measurements = []
    for norm, error, rate, expected in (
        ("L2", "l2", "l2_rate", 2),
        ("H1 seminorm", "h1_seminorm", "h1_rate", 1),
    ):
        samples = []
        for before, after in zip(rows, rows[1:]):
            actual = math.log2(before[error] / after[error])
            if not math.isclose(after[rate], actual, rel_tol=1e-13, abs_tol=1e-13):
                raise ValueError(f"{norm} rate does not match the recorded errors")
            samples.append({"index": after["n"], "cells": after["n"]**2,
                            "actual": actual, "expected": expected, "atol": 0.2, "rtol": 0})
        measurements.append(observation(case, f"{norm} convergence rate", reference, samples))
    return measurements


def step6_measurements(case, result):
    settings = {"degree": 2, "gauss_points": 3, "refine_fraction": 0.30, "coarsen_fraction": 0.03,
                "relative_tolerance": 1e-6, "ssor": 1.2, "max_iterations": 1000}
    if any(result["reference_settings"].get(name) != value for name, value in settings.items()):
        raise ValueError("unexpected discretization or solver in Step-6 evidence")
    reference = {"type": "independent_cpp",
                 "id": f"Native Step-6 study with deal.II {result['dealii_version']}"}
    measurements = []
    for route in ("free", "replay"):
        if set(result[route]) != set(STEP6_MODES):
            raise ValueError(f"unexpected Step-6 assembly paths in {route} evidence")
        for mode in STEP6_MODES:
            cycles = result[route][mode]["cycles"]
            if [row["cycle"] for row in cycles] != list(range(8)):
                raise ValueError(f"missing cycles in full Step-6 {route}/{mode} evidence")
            for key, name, tolerance in (
                ("solution_error", "scaled solution L2 error", 1e-9),
                ("action_error", "scaled sparse action L2 error", 1e-11),
            ):
                samples = [
                    {"index": row["cycle"], "cells": row["active_cells"],
                     "actual": row[key], "expected": 0, "atol": tolerance, "rtol": 0}
                    for row in cycles
                ]
                if any(sample["actual"] < 0 for sample in samples):
                    raise ValueError("Step-6 norm errors cannot be negative")
                measurements.append(observation(case, f"{route}/{mode} {name}", reference, samples))
    return measurements


def append_observations(evidence, source, environment, poisson, step6):
    validate(evidence)
    cases = {(case["id"], case["environment"]): case for case in evidence["cases"]}
    measurements = list(evidence["measurements"])
    for case_id, values, reader in (
        (POISSON, poisson, poisson_measurements),
        (STEP6, step6, step6_measurements),
    ):
        key = (case_id, environment)
        case = cases[key]
        if not case["attempted"] or case["source"] != source or case["expected_measurements"]:
            raise ValueError(f"{case_id} does not match the producing check")
        observations = reader(case, values)
        passed = all(
            abs(sample["actual"] - sample["expected"])
            <= sample["atol"] + sample["rtol"] * abs(sample["expected"])
            for observation in observations for sample in observation["sequence"]
        )
        cases[key] = {
            **case, "tutorial": "poisson" if case_id == POISSON else "step-6",
            "outcome": "passed" if passed else "failed",
            "reason": None if passed else "An observation exceeds its recorded tolerance",
            "expected_measurements": [item["name"] for item in observations],
        }
        measurements.extend(observations)
    return assemble(evidence["run"], evidence["environments"], cases.values(), measurements,
                    evidence["coverage"]["code"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--environment", required=True)
    parser.add_argument("--job-id", type=int, required=True)
    parser.add_argument("--poisson", type=Path, required=True)
    parser.add_argument("--step6", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = read_json(args.evidence)
    run = evidence["run"]
    source = {"job_id": args.job_id, "url":
              f"https://github.com/{run['repository']}/actions/runs/{run['id']}/job/{args.job_id}"}
    output = append_observations(evidence, source, args.environment,
                                 read_json(args.poisson), read_json(args.step6))
    args.output.write_text(json.dumps(output, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
