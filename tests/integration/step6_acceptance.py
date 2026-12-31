"""Compare all four adaptive assembly paths with the installed deal.II oracle."""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import dealii as d
import numpy as np


ASSEMBLY_RTOL = 1e-11
SOLUTION_RTOL = 1e-9
RESIDUAL_DELTA_RTOL = 1e-5
KELLY_RTOL = 2e-7
KELLY_ATOL = 1e-12


def load_example(path):
    spec = importlib.util.spec_from_file_location("step6_example", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def native_trace(oracle, output, *options):
    content = subprocess.check_output([str(oracle), "--full-system", *map(str, options)], text=True)
    output.write_text(content, encoding="utf-8")
    trace = json.loads(content)
    assert trace["schema_version"] == 1, "Unsupported native step-6 trace schema"
    return trace


def compare_norm(actual, expected, description, rtol=ASSEMBLY_RTOL):
    actual, expected = np.asarray(actual), np.asarray(expected)
    assert actual.shape == expected.shape, f"{description}: {actual.shape} != {expected.shape}"
    delta = actual - expected
    error = np.linalg.norm(delta.ravel()) / max(1., np.linalg.norm(expected.ravel()))
    if not error <= rtol:
        index = np.unravel_index(np.argmax(np.abs(delta)), delta.shape)
        raise AssertionError(f"{description}: scaled norm error {error:.3e} exceeds {rtol:.3e}. "
                             f"At {index} got {actual[index]:.17g}, expected {expected[index]:.17g}")
    return float(error)


def compare_mesh(space, mapping, expected, description):
    cells = {cell.id: cell for cell in space.active_cells()}
    reference = {cell["id"]: cell for cell in expected["cells"]}
    changed = sorted(cells.keys() ^ reference.keys())
    assert not changed, f"{description}: first unmatched CellId {changed[0]}"
    assert space.n_dofs == expected["n_dofs"], f"{description}: mismatched DoF count"

    # Match native global DoFs by CellId and the cell's local basis order.
    numbering = np.full(space.n_dofs, -1, dtype=int)
    for cell_id, cell in cells.items():
        native_cell = reference[cell_id]
        assert cell.level == native_cell["level"], f"{description}: wrong level for {cell_id}"
        compare_norm(cell.vertices, native_cell["vertices"], f"{description}: vertices of {cell_id}")
        for i, j in zip(native_cell["dofs"], cell.dof_indices, strict=True):
            assert numbering[i] in (-1, j), f"{description}: inconsistent DoF on {cell_id}"
            numbering[i] = j
    assert np.array_equal(np.sort(numbering), np.arange(space.n_dofs)), description
    points = d.DoFTools.map_dofs_to_support_points(space.dof_handler, mapping=mapping)
    compare_norm(points[numbering], expected["support_points"], f"{description}: support points")
    return cells, numbering


def compare_system(system, reference, numbering, description):
    n = len(numbering)
    free = np.asarray(reference["free_dofs"], dtype=int)
    is_free = np.zeros(n, dtype=bool)
    is_free[free] = True
    native_mask = [not system.constraints.is_constrained(int(index)) for index in numbering]
    assert np.array_equal(native_mask, is_free), f"{description}: distinct free DoFs"

    rhs = np.zeros(n)
    rhs[free] = reference["rhs"]
    rhs_error = compare_norm(system.rhs[numbering], rhs, f"{description}: lifted RHS")
    rows, columns, entries = np.asarray(reference["entries"], dtype=float).T
    rows, columns = rows.astype(int), columns.astype(int)
    random = np.random.default_rng(20261230)
    action_errors = []
    for probe in range(3):
        vector = np.zeros(n)
        vector[free] = random.standard_normal(len(free))
        expected = np.bincount(rows, weights=entries * vector[columns], minlength=n)
        python_order = np.empty(n)
        python_order[numbering] = vector
        actual = np.asarray(system.matrix.vmult(python_order.tolist()))[numbering]
        action_errors.append(compare_norm(actual, expected, f"{description}: sparse action {probe}"))
    return is_free, rhs_error, max(action_errors)


def compare_samples(example, mode, space, mapping, rule, cells, reference, description,
                    *, cache_dir, advection=False):
    # Global assembly is compared through the assembled sparse action. Its
    # raw UFL cell tensor can also be inspected through LocalAssembler.
    integrate = example.cell_integrator(mode, space, mapping, rule, advection=advection,
                                        cache_dir=cache_dir)
    fe = d.FEValues(space, rule, mapping=mapping)
    errors = []
    for sample in reference["samples"]:
        cell_id = sample["id"]
        cell = cells[cell_id]
        A, b = integrate(cell)
        fe.reinit(cell)
        points = fe.quadrature_points
        k = np.where((points * points).sum(axis=1) < 0.25, 20., 1.)
        assert np.array_equal(k, sample["coefficients"]), f"{description}: material at {cell_id}"
        compare_norm(points, sample["points"], f"{description}: quadrature points at {cell_id}")
        errors.append(compare_norm(A, sample["matrix"], f"{description}: local matrix at {cell_id}"))
        errors.append(compare_norm(b, sample["rhs"], f"{description}: local RHS at {cell_id}"))
    assert errors, f"{description}: no local samples"
    return max(errors)


def compare_solve(system, values, numbering, is_free, report, expected, description):
    tolerance = expected["tolerance"]
    assert report.converged and report.iterations > 0, f"{description}: zero-start CG failed"
    assert abs(report.residual_tolerance - tolerance) <= 1e-13 * tolerance, description
    residual = np.asarray(system.matrix.vmult(values.tolist())) - system.rhs
    actual_free = float(np.linalg.norm(residual[numbering[is_free]]))
    assert actual_free <= tolerance * (1. + 1e-8), f"{description}: free residual {actual_free:.3e}"
    assert abs(actual_free - report.free_residual_norm) <= 1e-12, description
    assert report.algebraic_residual_norm <= tolerance * (1. + 1e-8), description
    native_residual = expected["residual_l2"]
    delta = abs(actual_free - native_residual)
    assert delta <= RESIDUAL_DELTA_RTOL * tolerance, (
        f"{description}: free residual {actual_free:.3e} differs from native {native_residual:.3e} "
        f"by {delta:.3e} with CG target {tolerance:.3e}"
    )
    solution_error = compare_norm(values[numbering], expected["solution"],
                                  f"{description}: reconstructed solution", rtol=SOLUTION_RTOL)
    return solution_error, delta


def compare_kelly(eta, cells, expected, description):
    actual = np.asarray([eta[cells[cell["id"]]] for cell in expected])
    reference = np.asarray([cell["kelly"] for cell in expected])
    errors = np.abs(actual - reference)
    limit = KELLY_ATOL + KELLY_RTOL * np.abs(reference)
    bad = np.flatnonzero(~(errors <= limit))
    if len(bad):
        i = bad[0]
        raise AssertionError(f"{description}: Kelly at {expected[i]['id']} got {actual[i]:.9g}, "
                             f"expected {reference[i]:.9g}, limit {limit[i]:.3g}")
    return float(np.max(errors))


def compare_marks(actual, expected, cells, description):
    ties = []
    indicators = {cell["id"]: cell["kelly"] for cell in cells}
    for flag, fraction in (("r", 0.30), ("c", 0.03)):
        chosen = {key for key, value in actual.items() if value == flag}
        reference = {key for key, value in expected.items() if value == flag}
        affected = chosen ^ reference
        if not affected:
            continue
        target = int(fraction * len(cells))
        assert target and len(chosen) >= target, f"{description}: missing {flag} marks"
        cutoff = sorted(indicators.values(), reverse=flag == "r")[target - 1]
        # Native float rounding can change ties at this order statistic.
        allowance = 2. * abs(float(np.spacing(np.float32(cutoff))))
        for cell_id in sorted(affected):
            value = indicators[cell_id]
            assert abs(value - cutoff) <= allowance, (
                f"{description}: {flag} mark at {cell_id} outside cutoff {cutoff:.9g}; value {value:.9g}"
            )
            ties.append([flag, cell_id, cutoff, value])
    return ties


def compare_adaptation(records, native, description, *, replay):
    ties = []
    for record, cycle in zip(records, native, strict=True):
        actual, expected = record["adaptation"], cycle["adaptation"]
        label = f"{description}, cycle {cycle['cycle']}"
        if expected is None:
            assert actual is None, f"{label}: last cycle adapted the mesh"
            continue
        assert actual is not None, f"{label}: missing mesh change"
        reference_marks = dict(expected["marks"])
        ties.extend(compare_marks(actual["proposed_marks"], reference_marks, cycle["cells"], label))
        expected_applied = reference_marks if replay else actual["proposed_marks"]
        assert actual["marks"] == expected_applied, f"{label}: different applied flags"
        changed = sorted(set(actual["active_after"]) ^ set(map(tuple, expected["active_after"])))
        assert not changed, f"{label}: post-adaptation topology first differs at {changed[0]}"
    return ties


def compare_disk(example, mode, trace, replay, cache_dir):
    route = "replay" if replay is not None else "free"
    measurements = []
    expected_cycles = trace["cycles"]

    def observe(cycle, space, mapping, rule, system, values, eta, report):
        expected = expected_cycles[cycle]
        label = f"{mode} {route}, cycle {cycle}"
        cells, numbering = compare_mesh(space, mapping, expected, label)
        is_free, rhs_error, action_error = compare_system(system, expected["system"], numbering, label)
        solution_error, residual_error = compare_solve(
            system, values, numbering, is_free, report, expected["solve"], label,
        )
        measurements.append({
            "cycle": cycle,
            "rhs_error": rhs_error,
            "action_error": action_error,
            "local_error": compare_samples(example, mode, space, mapping, rule, cells,
                                           expected["system"], label, cache_dir=cache_dir),
            "solution_error": solution_error,
            "residual_error": residual_error,
            "kelly_error": compare_kelly(eta, cells, expected["cells"], label),
            "native_iterations": expected["solve"]["iterations"],
        })

    records = example.run_step6(mode, len(expected_cycles), replay=replay, observe=observe,
                                cache_dir=cache_dir)
    ties = compare_adaptation(records, expected_cycles, f"{mode} {route}", replay=replay is not None)
    for record, comparison in zip(records, measurements, strict=True):
        record.update(comparison)
    last = records[-1]
    error = max(record["solution_error"] for record in records)
    print(f"{mode} {route}: {last['active_cells']} cells, {last['n_dofs']} DoFs, "
          f"{last['iterations']} CG steps, largest scaled solution error {error:.3e}", flush=True)
    return {"cycles": records, "marking_ties": ties}


def compare_square(example, trace, cache_dir):
    expected, = trace["cycles"]
    reference = expected["asymmetric_system"]
    assert any(line[2] for line in reference["constraints"]), "Missing hanging-node fixture"
    assert any(len(set(sample["coefficients"])) > 1 for sample in reference["samples"]), (
        "Missing material jump fixture"
    )
    assert any(np.max(np.abs(np.asarray(sample["matrix"]) - np.asarray(sample["matrix"]).T)) > 1e-2
               for sample in reference["samples"]), "Missing nonsymmetric local tensor"

    tria = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(tria, [2, 2], (0., 0.), (1., 1.))
    next(iter(tria.active_cells())).set_refine_flag()
    tria.execute_coarsening_and_refinement()
    space = d.FunctionSpace(tria, "Q", 2)
    mapping, rule = d.MappingQ1(), d.QGauss(3)
    cells, numbering = compare_mesh(space, mapping, expected, "nonsymmetric square")
    for mode in example.MODES:
        system = example.assemble_step6(mode, space, mapping, rule, advection=True, cache_dir=cache_dir)
        label = f"{mode} nonsymmetric square"
        compare_samples(example, mode, space, mapping, rule, cells, reference, label,
                        advection=True, cache_dir=cache_dir)
        compare_system(system, reference, numbering, label)

    integrate = example.cell_integrator("numpy", space, mapping, rule, advection=True)
    builder = d.SystemAssembler(space, [d.DirichletBC(space, 0., 0)], mapping=mapping)
    for cell in space.active_cells():
        A, b = integrate(cell)
        builder.add(cell, 2. * A, 2. * b)
    try:
        compare_system(builder.finalize(), reference, numbering, "doubled quadrature weights")
    except AssertionError as error:
        assert "lifted RHS" in str(error), f"Wrong weights failed for an unexpected reason: {error}"
    else:
        raise AssertionError("The numerical comparison accepted doubled quadrature weights")
    print("Nonsymmetric hanging-node square passed and doubled quadrature weights were rejected", flush=True)


def run(oracle, example_path, output, full):
    output.mkdir(parents=True, exist_ok=True)
    example = load_example(example_path)
    plan_path = output / "disk.flags"
    profile = () if full else ("--compact",)
    free = native_trace(oracle, output / "reference-free.json", *profile, "--write-plan", plan_path)
    fixed = native_trace(oracle, output / "reference-replay.json", "--replay", plan_path)
    replay = example.read_plan(plan_path)
    assert len(free["cycles"]) == len(fixed["cycles"]) == (8 if full else 2)
    assert any(len(set(sample["coefficients"])) > 1
               for sample in fixed["cycles"][0]["system"]["samples"]), "Missing disk material jump"
    assert any(line[2] for cycle in fixed["cycles"][1:]
               for line in cycle["system"]["constraints"]), "Missing adaptive disk hanging DoFs"

    cache_dir = output / "kernels"
    square = native_trace(oracle, output / "reference-square.json", "--nonconforming-square")
    compare_square(example, square, cache_dir)
    results = {"dealii_version": free["dealii_version"], "reference_settings": free["settings"]}
    results["replay"] = {mode: compare_disk(example, mode, fixed, replay, cache_dir)
                         for mode in example.MODES}
    results["free"] = {mode: compare_disk(example, mode, free, None, cache_dir)
                       for mode in example.MODES}
    (output / "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if not full:
        traces = output / "cli"
        subprocess.run([sys.executable, str(example_path), "--mode", "numpy", "--solver", "cg",
                        "--cycles", "2", "--replay", str(plan_path), "--trace-dir", str(traces)], check=True)
        initial = json.loads((traces / "cycle-00.json").read_text(encoding="utf-8"))
        final = json.loads((traces / "cycle-01.json").read_text(encoding="utf-8"))
        assert initial["adaptation"]["marks"] == dict(fixed["cycles"][0]["adaptation"]["marks"])
        assert len(final["cells"]) == len(fixed["cycles"][1]["cells"])
        assert final["adaptation"] is None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--example", type=Path,
                        default=Path(__file__).resolve().parents[1] / "reference/step6/python_reference.py")
    parser.add_argument("--full", action="store_true", help="Compare all eight solves")
    parser.add_argument("--output-dir", type=Path, help="Retain native traces and comparison data")
    args = parser.parse_args()
    if args.output_dir is None:
        with TemporaryDirectory(prefix="step6-acceptance-") as temporary:
            run(args.oracle, args.example, Path(temporary), args.full)
    else:
        run(args.oracle, args.example, args.output_dir, args.full)


if __name__ == "__main__":
    main()
