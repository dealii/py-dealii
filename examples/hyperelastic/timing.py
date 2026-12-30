"""Initial scalar timing protocol; no speed acceptance thresholds."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import statistics
import tempfile
from time import perf_counter

import dealii as d
from dealii.binding import bind_form
import numpy as np
import ufl


def samples(call, repeat):
    times = []
    for _ in range(repeat):
        start = perf_counter()
        call()
        times.append(perf_counter()-start)
    return dict(seconds=times, median=statistics.median(times), minimum=min(times),
                maximum=max(times))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=int, default=16)
    parser.add_argument("--degree", type=int, choices=(1, 2), default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--compiler", default="c++")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 3 or args.cells < 1:
        parser.error("use repeat >= 3 and cells >= 1")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    mesh = d.Triangulation()
    d.GridGenerator.subdivided_hyper_rectangle(
        mesh, [args.cells, args.cells], (0., 0.), (1., 1.), colorize=True
    )
    V = d.FunctionSpace(mesh, "Q", args.degree)
    p, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    state, direction = d.Function(V), d.Function(V)
    state.assign(np.random.default_rng(42).normal(size=V.n_dofs))
    direction.assign(np.random.default_rng(815).normal(size=V.n_dofs))
    a = ((1+state**2)*v*p + ufl.inner(ufl.grad(v), ufl.grad(p)))*ufl.dx
    bcs = [d.DirichletBC(V, 0., 0), d.DirichletBC(V, 0., 1)]
    n = 4
    opts = dict(cache_dir=args.cache_dir, quadrature=d.QGauss(n))
    # Each call gets an empty application artifact cache. Compiler cache remains
    # enabled: this is cold JIT artifact creation, not guaranteed cold machine I/O.
    def cold():
        with tempfile.TemporaryDirectory(dir=args.cache_dir) as directory:
            bind_form(a, cache_dir=Path(directory), compiler=args.compiler)
    cold_times = samples(cold, args.repeat)
    bound = bind_form(a, cache_dir=args.cache_dir, compiler=args.compiler)
    bind_form(a, cache_dir=args.cache_dir, compiler=args.compiler)
    rebind_times = samples(lambda: bind_form(a, cache_dir=args.cache_dir,
                                            compiler=args.compiler), args.repeat)
    prepare_times = samples(bound.prepare, args.repeat)
    # Verify constrained assembled/action equality before collecting timings.
    from dealii.assembly import prepare_constraints
    c = prepare_constraints(V, bcs)
    h = c.homogeneous().distribute(direction.snapshot()[1].tolist())
    expected = np.asarray(d.assemble(bound, **opts).vmult(h))
    expected[[c.is_constrained(i) for i in range(V.n_dofs)]] = 0
    errors = {}
    for method in ("fe_values", "matrix_free"):
        actual = d.apply(a, direction, bcs, method=method, **opts)
        errors[method] = float(np.linalg.norm(actual-expected)/max(1., np.linalg.norm(expected)))
        if errors[method] >= 1e-11:
            raise AssertionError(f"{method} numerical comparison failed: {errors[method]}")
    # Public apply includes lowering, warm kernel lookup, snapshotting, setup,
    # packing, integration and scatter. It does not expose a persistent operator.
    timings = dict(cold_jit_bind=cold_times, warm_rebind=rebind_times,
                   bound_prepare=prepare_times,
                   bound_assembly=samples(lambda: d.assemble(bound, **opts), args.repeat))
    for method in ("fe_values", "matrix_free"):
        timings[method] = samples(lambda: d.apply(a, direction, bcs, method=method, **opts),
                                 args.repeat)
    result = dict(platform=platform.platform(), python=platform.python_version(),
                  packages={key: importlib.metadata.version(key) for key in
                            ("py-dealii", "dealii-ufl", "fenics-ufl", "numpy", "nanobind")},
                  cells_per_axis=args.cells, degree=args.degree, dofs=V.n_dofs,
                  quadrature=n, repeat=args.repeat, seed_state=42, seed_direction=815,
                  threads={key: os.environ.get(key) for key in
                           ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                            "DEAL_II_NUM_THREADS")},
                  affinity=sorted(os.sched_getaffinity(0)), action_relative_errors=errors,
                  timings=timings)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2)+"\n")
    for name, data in timings.items():
        print(f"{name}: median={data['median']:.6g}s range="
              f"[{data['minimum']:.6g}, {data['maximum']:.6g}]s")
    print("action_relative_errors:", errors)
    print("PASS: numerical equivalence; no timing thresholds")


if __name__ == "__main__":
    main()
