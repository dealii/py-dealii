"""Opt-in adapters for the established CMake/CTest suites.

The filename is intentionally outside pytest's default pattern. Select this
module explicitly so existing CTest workflows do not run the same cases twice.
"""

from dataclasses import dataclass
from pathlib import Path
import re
import sys

import pytest

from scripts.native_test import run_process


REPOSITORY = Path(__file__).resolve().parents[1]
CONFIG = "Release"


@dataclass(frozen=True)
class Suite:
    source: str
    options: tuple[str, ...] = ()
    binding: str | None = None
    generate_header: bool = False


SUITES = {
    "assembly": Suite("tests/assembly"),
    "action": Suite("tests/action"),
    "linear": Suite("tests/linear"),
    "reference": Suite("tests/reference", ("-DPY_DEALII_REFERENCE_PYTHON_TESTS=ON",
                                              "-DPY_DEALII_REFERENCE_RUNTIME_TESTS=ON")),
    "runtime": Suite("runtime", ("-DBUILD_TESTING=ON",), binding="nanobind"),
    "jit-native": Suite("tests/jit/native"),
    "compiler-consumer": Suite("examples/compiler", ("-DUSE_VECTORIZED_ARRAY=ON",), generate_header=True),
    "binding-pybind11": Suite("runtime/cpp/discretization", ("-DPY_DEALII_BINDING=pybind11",),
                              binding="pybind11"),
    "binding-nanobind": Suite("runtime/cpp/discretization", ("-DPY_DEALII_BINDING=nanobind",),
                               binding="nanobind"),
}

# CTest remains the executable/test registry. Only its case names are projected
# here so collection works without configuring CMake. The coverage test checks
# this projection against the CMake sources.
CASES = {
    "assembly": {
        "assembly_scalar_cell": ("scalar_cell_test",),
        "assembly_scalar_system": ("scalar_system_test",),
        "assembly_vector_cell": ("vector_cell_test",),
        "assembly_hp_family_prototype": ("hp_family_prototype_test",),
    },
    "action": {
        "action_scalar": ("scalar_action_test",),
        "action_vector": ("vector_action_test",),
        "action_triangle": ("triangle_action_test",),
    },
    "linear": {
        "linear_serial_system": ("serial_system_test",),
        "linear_serial_system_no_umfpack": ("serial_system_no_umfpack_test",),
        "linear_block_ssor": ("block_ssor_test",),
    },
    "reference": {
        "reference_step6_compact": ("step6_reference",),
        "reference_step6_square": ("step6_reference",),
        "reference_poisson_mixed": ("poisson_reference",),
        "reference_triangle_amr": ("triangle_amr_reference",),
        "reference_fevalues": ("cell_reference",),
        "reference_poisson": ("poisson_reference",),
        "reference_step10_runtime": ("step10_reference",),
        "reference_step11_runtime": ("step11_reference",),
        "reference_step1_tutorial": ("step1_reference",),
        "reference_step6_trace": ("step6_reference",),
        "reference_step2_runtime": ("step2_reference",),
        "reference_step4_manual_runtime": ("step4_reference",),
        "reference_step6_runtime": ("step6_reference",),
        "reference_step8_runtime": ("step8_reference",),
        "reference_triangle_amr_runtime": ("triangle_amr_reference",),
        "reference_step9_workstream": ("step9_reference",),
        "reference_step13_tutorial": ("step13_reference",),
    },
    "runtime": {
        "native_parameter_handler": ("test_native_parameter_handler",),
        "native_quadrature": ("test_native_quadrature",),
        "native_discrete_time": ("_native", "test_reference_discrete_time"),
        "native_manifold": ("_native", "test_reference_manifold"),
        "native_grid_in": ("_native", "test_ucd_reference"),
        "native_gmsh_streams": ("_native", "test_msh_reference"),
        "native_cells": ("test_native_cells",),
        "native_tagged_connectivity": ("test_native_tagged_connectivity",),
        "native_step_one_grids": ("test_native_step_one_grids",),
        "native_cell_data": ("test_native_cell_data",),
        "native_kelly": ("_native", "test_reference_kelly"),
        "native_error_norms": ("_native", "test_reference_error_norms"),
        "native_discretization": ("_native",),
        "native_fe_nothing": ("_native", "test_reference_fe_nothing"),
        "native_fe_values": ("_native", "test_reference_fe_values"),
        "native_mg_constraints": ("_native", "test_reference_mg_constraints"),
        "native_mg_levels": ("_native", "test_reference_mg_levels"),
        "native_raviart_thomas": ("_native", "test_reference_raviart_thomas"),
        "native_face_values": ("_native", "test_reference_face_values"),
        "native_mapping_q": ("_native", "test_reference_mapping_q"),
        "native_mapping_q_cache": ("test_native_mapping_q_cache",),
        "native_affine_constraints": ("_native", "test_reference_cells"),
        "native_fesystem": ("_native", "test_reference_cells"),
        "native_point_values": ("_native", "test_reference_point_values"),
        "native_boundary_values": ("_native", "test_reference_boundary_values"),
        "native_solution_transfer": ("_native", "test_reference_solution_transfer"),
        "native_dof_support_points": ("_native", "test_reference_support_points"),
        "native_point_source": ("_native", "test_reference_point_source"),
        "native_dof_numbering": ("_native", "test_reference_dof_numbering"),
        "native_sparsity": ("_native", "test_reference_sparsity"),
        "native_simplex_dgp": ("_native", "test_reference_simplex_dgp"),
        "native_multigrid_components": ("test_native_multigrid_components",),
        "native_matrix_tools": ("_native", "test_reference_matrix_tools"),
        "native_assembly": ("_native", "test_point_rank0", "test_point_rank1", "test_point_rank2",
                            "test_point_moment", "test_reference_cells"),
        "native_cylinder_shell": ("_native", "test_reference_cylinder_shell"),
        "native_hexahedron": ("test_native_hexahedron",),
        "native_boundary_marking": ("_native", "test_reference_boundary_marking"),
        "native_grid_vtk": ("_native", "test_vtk_reference"),
    },
    "jit-native": {
        "conditional_vectorized_kernel": ("conditional_consumer",),
        "scalar_math_vectorized_kernel": ("scalar_math_consumer",),
    },
    "compiler-consumer": {"analytic_header_consumer": ("consume",)},
    "binding-pybind11": {"native_discretization_binding": ("_binding_probe",)},
    "binding-nanobind": {"native_discretization_binding": ("_binding_probe",)},
}


# The standalone CTest entry runs the same unittest module that pytest already
# discovers in tests/reference. Never invoke pytest recursively from an adapter.
DIRECT_PYTHON_CASES = {"reference": {"reference_oracles"}}


class NativeBuilds:
    def __init__(self, config, selected):
        self.base = Path(config.getoption("native_build_root")).resolve()
        self.explicit = {}
        for spec in config.getoption("native_build_dir"):
            suite, separator, directory = spec.partition("=")
            if not separator or suite not in SUITES or not directory or suite in self.explicit:
                raise pytest.UsageError(f"Pass one --native-build-dir SUITE=DIR per suite, got {spec!r}")
            self.explicit[suite] = Path(directory).resolve()
        self.extra = config.getoption("native_cmake_arg")
        self.build_timeout = config.getoption("native_build_timeout")
        self.test_timeout = config.getoption("native_test_timeout")
        if min(self.build_timeout, self.test_timeout) <= 0:
            raise pytest.UsageError("Native build and test timeouts must be positive")
        self.allow_skip = config.getoption("native_allow_optional_skip")
        self.targets = {}
        for case in selected:
            suite, name = case["suite"], case["name"]
            self.targets.setdefault(suite, set()).update(CASES[suite][name])
        self.results = {}

    def prepare(self, name):
        if name not in self.results:
            # Cache failures too. A missing dependency should produce one
            # configure attempt even when several cases select the same suite.
            self.results[name] = self.build(name)
        return self.results[name]

    def build(self, name):
        suite = SUITES[name]
        build = self.explicit.get(name, self.base / name)
        options = [*suite.options,
                   f"-DPython_EXECUTABLE={sys.executable}", f"-DPython3_EXECUTABLE={sys.executable}"]
        if suite.binding:
            flag = "--cmake_dir" if suite.binding == "nanobind" else "--cmakedir"
            probe = run_process([sys.executable, "-m", suite.binding, flag],
                                cwd=REPOSITORY, timeout=self.build_timeout)
            if probe.status != "passed":
                return build, probe
            options.append(f"-D{suite.binding}_DIR={probe.stdout.strip()}")
        if suite.generate_header:
            generated = build / "generated"
            generate = run_process(
                [sys.executable, str(REPOSITORY / suite.source / "reaction_diffusion.py"),
                 "--output-dir", str(generated)], cwd=REPOSITORY, timeout=self.build_timeout,
            )
            if generate.status != "passed":
                return build, generate
            options.append(f"-DGENERATED_DIR={generated}")
        configure = run_process(
            ["cmake", "-S", str(REPOSITORY / suite.source), "-B", str(build),
             f"-DCMAKE_BUILD_TYPE={CONFIG}", *options, *self.extra],
            cwd=REPOSITORY, timeout=self.build_timeout,
        )
        if configure.status != "passed":
            return build, configure
        result = run_process(["cmake", "--build", str(build), "--config", CONFIG,
                              "--target", *sorted(self.targets[name])],
                             cwd=REPOSITORY, timeout=self.build_timeout)
        return build, result


@pytest.fixture(scope="session")
def native_builds(pytestconfig, request):
    selected = (item.callspec.params for item in request.session.items if item.path == Path(__file__))
    return NativeBuilds(pytestconfig, selected)


def case_id(suite, name):
    return f"{suite}-{name}" if suite.startswith("binding-") else name


def run_ctest(build, name, timeout):
    return run_process(
        ["ctest", "--test-dir", str(build), "-C", CONFIG, "--no-tests=error", "--verbose",
         "--timeout", str(timeout), "-R", f"^{re.escape(name)}$"],
        cwd=REPOSITORY, timeout=timeout + 15,
    )


@pytest.mark.parametrize(("suite", "name"), [
    pytest.param(suite, name, id=case_id(suite, name))
    for suite, names in CASES.items() for name in names
])
def test_native(native_builds, suite, name, request):
    first = suite not in native_builds.results
    build, preparation = native_builds.prepare(suite)
    properties = request.node.user_properties
    properties.append(("native_suite", suite))
    if first:
        properties.append(("native_build_duration_seconds", preparation.duration_seconds))
    if preparation.status != "passed":
        properties.append(("native_phase", "build"))
        properties.append(("native_status", preparation.status))
        pytest.fail(preparation.report(), pytrace=False)

    result = run_ctest(build, name, native_builds.test_timeout)
    not_run = re.search(r"\*\*\*(?:Skipped|Not Run|Disabled)\b", result.stdout)
    status = result.status
    if re.search(r"\*\*\*Timeout\b", result.stdout):
        status = "timeout"
    if not_run and status == "passed":
        status = "skipped" if name == "reference_step1_tutorial" and native_builds.allow_skip else "failed"
    properties.append(("native_phase", "execution"))
    properties.append(("native_status", status))
    for key in ("returncode", "duration_seconds", "reproducer"):
        properties.append((f"native_{key}", getattr(result, key)))
    if status == "skipped":
        pytest.skip(result.report())
    if status != "passed":
        pytest.fail(result.report(), pytrace=False)
    print(result.report())
