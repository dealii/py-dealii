"""Validate the native trace with independent Q1 geometry and Q2 polynomials."""

from collections import defaultdict
from copy import deepcopy
from itertools import product
import json
from math import hypot, isfinite, sqrt
from pathlib import Path
import subprocess
import sys
import tempfile


NODES = (
    (0, 0), (1, 0), (0, 1), (1, 1),
    (0, 0.5), (1, 0.5), (0.5, 0), (0.5, 1), (0.5, 0.5),
)
GAUSS = tuple(zip(((1 - sqrt(0.6)) / 2, 0.5, (1 + sqrt(0.6)) / 2), (5/18, 4/9, 5/18)))


def close(actual, expected, context):
    error = abs(actual - expected)
    tolerance = max(2e-12, 2e-12 * max(abs(actual), abs(expected)))
    if not isfinite(actual) or not isfinite(expected) or error > tolerance:
        raise AssertionError(
            f"{context}: actual={actual:.17g}, expected={expected:.17g}, "
            f"error={error:.17g}, tolerance={tolerance:.17g}"
        )


def mapped(vertices, weights):
    return [sum(weight * vertex[i] for weight, vertex in zip(weights, vertices)) for i in range(2)]


def bilinear(x, y):
    return ((1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y)


def lagrange(x):
    return {
        0: ((1 - x) * (1 - 2 * x), 4 * x - 3),
        0.5: (4 * x * (1 - x), 4 - 8 * x),
        1: (x * (2 * x - 1), 4 * x - 1),
    }


def contributions(vertices, advection=False):
    n = len(NODES)
    matrix = [[0.0] * n for _ in NODES]
    rhs = [0.0] * n
    points = []
    coefficients = []
    for (y, wy), (x, wx) in product(GAUSS, repeat=2):
        point = mapped(vertices, bilinear(x, y))
        points.append(point)
        coefficient = 20 if hypot(*point) < 0.5 else 1
        coefficients.append(coefficient)
        x_xi, y_xi = mapped(vertices, (y - 1, 1 - y, -y, y))
        x_eta, y_eta = mapped(vertices, (x - 1, -x, 1 - x, x))
        det = x_xi * y_eta - x_eta * y_xi
        wxwy = wx * wy * det
        lx, ly = lagrange(x), lagrange(y)
        values, gradients = [], []
        for xi, eta in NODES:
            vx, dx = lx[xi]
            vy, dy = ly[eta]
            values.append(vx * vy)
            gradients.append(((y_eta * dx * vy - y_xi * vx * dy) / det,
                              (-x_eta * dx * vy + x_xi * vx * dy) / det))
        for i, (gx, gy) in enumerate(gradients):
            rhs[i] += wxwy * values[i]
            for j, (hx, hy) in enumerate(gradients):
                integrand = coefficient * (gx * hx + gy * hy)
                if advection:
                    integrand += values[i] * hx
                matrix[i][j] += wxwy * integrand
    return points, coefficients, matrix, rhs


def verify_local(cycle, system_name="system"):
    cells = {cell["id"]: cell for cell in cycle["cells"]}
    for cell in cells.values():
        for local_dof, (x, y) in zip(cell["dofs"], NODES, strict=True):
            support_point = cycle["support_points"][local_dof]
            expected = mapped(cell["vertices"], bilinear(x, y))
            for actual, coordinate in zip(support_point, expected, strict=True):
                close(actual, coordinate, f"DoF mapping on {cell['id']}")
    for sample in cycle[system_name]["samples"]:
        vertices = cells[sample["id"]]["vertices"]
        points, coefficients, matrix, rhs = contributions(vertices, system_name == "asymmetric_system")
        assert sample["coefficients"] == coefficients, f"diffusion predicate on {sample['id']}"
        for actual, expected in zip(sample["points"], points, strict=True):
            for coordinate, reference in zip(actual, expected, strict=True):
                close(coordinate, reference, f"QGauss point on {sample['id']}")
        for actual_row, expected_row in zip(sample["matrix"], matrix, strict=True):
            for actual, expected in zip(actual_row, expected_row, strict=True):
                close(actual, expected, f"local matrix on {sample['id']}")
        for actual, expected in zip(sample["rhs"], rhs, strict=True):
            close(actual, expected, f"local rhs on {sample['id']}")


def verify_square_scatter(cycle, system_name):
    system = cycle[system_name]
    projection = {i: [(i, 1.0)] for i in system["free_dofs"]}
    assert any(entries for _, _, entries in system["constraints"]), "expected hanging DoFs"
    for i, offset, entries in system["constraints"]:
        close(offset, 0.0, f"homogeneous constraint at DoF {i}")
        projection[i] = entries
        if entries:
            x, y = cycle["support_points"][i]
            vertical = x == 0.5
            assert vertical or y == 0.5, "hanging DoF is off the coarse-fine boundary"
            shape = lagrange(2 * (y if vertical else x))
            # The face endpoint on the square boundary has prescribed value zero.
            expected = {(0.5, t / 2) if vertical else (t / 2, 0.5): shape[t][0]
                        for t in (0.5, 1) if shape[t][0] != 0}
            stored_weights = {tuple(cycle["support_points"][j]): weight for j, weight in entries}
            assert stored_weights.keys() == expected.keys()
            for coordinate, weight in expected.items():
                close(stored_weights[coordinate], weight, "hanging node weight")
    free_matrix = defaultdict(float)
    free_rhs = defaultdict(float)
    for cell in cycle["cells"]:
        _, _, matrix, rhs = contributions(cell["vertices"], system_name == "asymmetric_system")
        dofs = cell["dofs"]
        for i, row in enumerate(dofs):
            for free_row, test in projection[row]:
                free_rhs[free_row] += test * rhs[i]
                for j, col in enumerate(dofs):
                    for free_col, trial in projection[col]:
                        free_matrix[free_row, free_col] += test * matrix[i][j] * trial
    stored = {(i, j): value for i, j, value in system["entries"]}
    for entry in free_matrix.keys() | stored.keys():
        close(stored.get(entry, 0.0), free_matrix.get(entry, 0.0), "constrained scatter")
    for i, actual in zip(system["free_dofs"], system["rhs"], strict=True):
        close(actual, free_rhs[i], "constrained rhs")


def rejects(mutation, check, diagnostic):
    try:
        check(mutation)
    except AssertionError as error:
        assert diagnostic in str(error), error
    else:
        raise AssertionError(f"check accepted corrupted {diagnostic}")


def verify_negatives(disk, square):
    flipped = deepcopy(disk)
    mixed = next(sample for sample in flipped["system"]["samples"] if len(set(sample["coefficients"])) == 2)
    mixed["coefficients"] = [21 - k for k in mixed["coefficients"]]
    rejects(flipped, verify_local, "diffusion predicate")

    wrong_boundary = deepcopy(square)
    constraints = wrong_boundary["system"]["constraints"]
    boundary = next(row for row in constraints if not row[2])
    boundary[1] = 0.125
    rejects(wrong_boundary, lambda data: verify_square_scatter(data, "system"),
            "homogeneous constraint")

    wrong_hanging_weight = deepcopy(square)
    constraints = wrong_hanging_weight["system"]["constraints"]
    hanging_entries = next(entries for _, _, entries in constraints if entries)
    hanging_entries[0][1] += 0.125
    rejects(wrong_hanging_weight, lambda data: verify_square_scatter(data, "system"),
            "hanging node weight")

    transposed = deepcopy(square)
    sample = transposed["asymmetric_system"]["samples"][0]
    sample["matrix"] = list(zip(*sample["matrix"]))
    rejects(transposed, lambda data: verify_local(data, "asymmetric_system"), "local matrix")

    misnumbered = deepcopy(disk)
    dofs = misnumbered["cells"][0]["dofs"]
    dofs[0], dofs[1] = dofs[1], dofs[0]
    rejects(misnumbered, verify_local, "DoF mapping")


def topology(cycle):
    return {cell["id"]: cell["level"] for cell in cycle["cells"]}


def read_run(executable, *args):
    completed = subprocess.run([executable, *args], check=True, stdout=subprocess.PIPE)
    return json.loads(completed.stdout)


def main(executable):
    with tempfile.TemporaryDirectory() as output:
        plan = Path(output) / "disk.flags"
        disk = read_run(executable, "--compact", "--write-plan", plan)
        replay = read_run(executable, "--replay", plan)
        lines = plan.read_text().splitlines()
        action, _ = lines[-1].split()
        lines[-1] = f"{action} unknown-cell"
        plan.write_text("\n".join(lines) + "\n")
        rejected = subprocess.run([executable, "--replay", plan], capture_output=True, text=True)
        assert rejected.returncode != 0 and "unknown CellId" in rejected.stderr, rejected.stderr

    assert disk["schema_version"] == 1 and disk["case"] == "disk"
    first, second = disk["cycles"]
    assert len(first["cells"]) == 20 and len(second["cells"]) > len(first["cells"])
    assert len({cell["id"] for cell in first["cells"]}) == 20
    assert any(len(set(sample["coefficients"])) == 2 for sample in first["system"]["samples"])
    assert dict(first["adaptation"]["active_after"]) == topology(second)
    assert second["adaptation"] is None
    for expected, actual in zip(disk["cycles"], replay["cycles"], strict=True):
        assert topology(expected) == topology(actual)
        assert expected["n_dofs"] == actual["n_dofs"]
        for key in ("rhs_l2", "matrix_frobenius"):
            close(actual["system"][key], expected["system"][key], key)
        assert 0 < actual["solve"]["residual_l2"] <= actual["solve"]["tolerance"]
        assert actual["tight_solve"]["residual_l2"] <= actual["tight_solve"]["tolerance"] * 1.1
        verify_local(expected)

    square, = read_run(executable, "--nonconforming-square")["cycles"]
    assert len(square["cells"]) == 7 and set(topology(square).values()) == {0, 1}
    for system_name in ("system", "asymmetric_system"):
        verify_local(square, system_name)
        verify_square_scatter(square, system_name)
    verify_negatives(first, square)


if __name__ == "__main__":
    main(sys.argv[1])
