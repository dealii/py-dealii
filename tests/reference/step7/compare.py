"""Extract and compare the independent C++ Step-7 trace."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


NORMS = ("L2", "H1_seminorm", "Linfty")
REFERENCE = Path(__file__).with_name("v9.8.0.json")


def read_cpp_trace(path):
    studies = {}
    with path.open() as trace:
        for line in trace:
            if not line.startswith("STEP7 "):
                continue
            _, degree, method, cycle, cells, dofs, l2, h1, linfty, *ids = line.split()
            assert len(ids) == int(cells)
            mesh = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
            row = dict(cycle=int(cycle), cells=int(cells), dofs=int(dofs), mesh_sha256=mesh,
                       errors=[float(value) for value in (l2, h1, linfty)])
            studies.setdefault(f"Q{degree} {method}", []).append(row)
    assert set(studies) == {f"Q{degree} {method}" for degree in (1, 2)
                            for method in ("global", "adaptive")}
    for label, rows in studies.items():
        assert [row["cycle"] for row in rows] == list(range(5 if label.endswith("global") else 9))
    return studies


def compare_study(label, rows, reference, *, full):
    uniform = label.endswith("global")
    assert len(rows) == ((5 if full else 3) if uniform else (9 if full else 6))
    matched, max_relative_gap = 0, 0.0
    for actual, expected in zip(rows, reference[:len(rows)], strict=True):
        assert actual["cycle"] == expected["cycle"]
        assert actual["sample_count"] == (16 if label.startswith("Q1") else 36)
        # Match the C++ float cell storage before comparing norms.
        same_mesh = actual["mesh_sha256"] == expected["mesh_sha256"]
        if uniform or actual["cycle"] == 0:
            assert same_mesh
        errors = np.array(actual["cpp_precision"])
        baseline = np.array(expected["errors"])
        assert np.all(np.isfinite(errors)) and np.all(errors > 0)
        if same_mesh:
            matched += 1
            assert (actual["cells"], actual["dofs"]) == (expected["cells"], expected["dofs"])
            np.testing.assert_allclose(errors, baseline, atol=1e-10, rtol=2e-6,
                                       err_msg=f"{label}, cycle {actual['cycle']}")
            max_relative_gap = max(max_relative_gap, float(np.max(np.abs(errors / baseline - 1))))
        else:
            # Indicator ties can select different cells. Keep this check
            # about convergence at comparable cost, rather than mesh identity.
            np.testing.assert_allclose([actual["cells"], actual["dofs"]],
                                       [expected["cells"], expected["dofs"]], rtol=0.07)
            np.testing.assert_allclose(errors, baseline, rtol=0.18,
                                       err_msg=f"{label}, cycle {actual['cycle']} with different marking")
    if uniform and full:
        orders = np.log2([rows[-2][name] / rows[-1][name] for name in NORMS[:2]])
        expected_orders = [1.99, 1.00] if label.startswith("Q1") else [2.99, 1.99]
        np.testing.assert_allclose(orders, expected_orders, rtol=0, atol=0.02)
    return matched, max_relative_gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpp-trace", type=Path, help="use a fresh C++ run instead of the saved 9.8.0 trace")
    parser.add_argument("--write-reference", type=Path, help="extract a fixture from --cpp-trace")
    parser.add_argument("python_run", nargs="?", type=Path, help="JSON written by step7.py")
    parser.add_argument("--full", action="store_true", help="expect the full study in python_run")
    args = parser.parse_args()
    if args.write_reference and not args.cpp_trace:
        parser.error("--write-reference requires --cpp-trace")
    reference = (read_cpp_trace(args.cpp_trace) if args.cpp_trace
                 else json.loads(REFERENCE.read_text())["studies"])
    if args.write_reference:
        args.write_reference.write_text(json.dumps({
            "source": "dealii/dealii v9.8.0 examples/step-7/step-7.cc",
            "source_commit": "02c5025ef5e042381dbd5772a73691520a4b1aea",
            "deal_ii": "9.8.0",
            "studies": reference,
        }, indent=2) + "\n")
    if args.python_run:
        payload = json.loads(args.python_run.read_text())
        assert payload["studies"].keys() == reference.keys()
        for label, rows in payload["studies"].items():
            matched, gap = compare_study(label, rows, reference[label], full=args.full)
            field_gap = max(row["field_gap"] for row in rows)
            print(f"{label}: {matched}/{len(rows)} identical C++ meshes, "
                  f"max relative error gap {gap:.3g}, "
                  f"max Python/UFL nodal gap {field_gap:.3g}")


if __name__ == "__main__":
    main()
