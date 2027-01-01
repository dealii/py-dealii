"""Compile generated headers and call them from Python on Linux and macOS."""

import ctypes
import fcntl
import hashlib
import json
from dataclasses import asdict
import os
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory

from dealii_ufl.ir import PointwiseExpression, PointwiseForm

from .codegen import generate_header


_WRAPPER = """
#include "kernel.hpp"

extern "C" unsigned dealii_ufl_input_count_v1()
{
  return dealii_ufl_kernel::input_count;
}

extern "C" unsigned dealii_ufl_output_count_v1()
{
  return dealii_ufl_kernel::output_count;
}

extern "C" int dealii_ufl_pointwise_v1(const double *in, double *out)
{
  return dealii_ufl_kernel::evaluate_checked(in, out) ? 0 : 1;
}

extern "C" const char *dealii_ufl_diagnose_v1(const double *in, double *out, double *value)
{
  const auto failure = dealii_ufl_kernel::evaluate_diagnosed(in, out);
  if (failure.operation)
    *value = failure.value;
  return failure.operation;
}

extern "C" int dealii_ufl_batch_v1(int size, const unsigned char *active,
                                  const double *in, double *out)
{
  for (int i = 0; i < size; ++i)
    {
      double *row = out + i * dealii_ufl_kernel::output_count;
      if (active[i])
        {
          if (dealii_ufl_pointwise_v1(in + i * dealii_ufl_kernel::input_count, row))
            return i + 1;
        }
      else
        for (unsigned j = 0; j < dealii_ufl_kernel::output_count; ++j)
          row[j] = 0.0;
    }
  return 0;
}
"""


class Kernel:
    """Hold the loaded library and its checked scalar and batched entry points.

    Domain errors and non-finite values raise FloatingPointError. A nonlinear
    bridge can evaluate a lowered determinant or log-determinant form on its
    candidate samples through the ordinary call/batch interfaces. A determinant
    alone may be nonpositive: callers must test positivity; a log-determinant
    kernel rejects nonpositive determinants before taking the logarithm.

    ABI v1 symbols and statuses are unchanged: scalar failure is 1, batch
    failure is the first failing active lane plus one, and success is zero.
    Outputs must be discarded on failure; batch rows after failure are not run.
    """

    def __init__(self, path: Path, input_count: int, output_count: int):
        self.path = path
        self.manifest_path = path.with_name("manifest.json")
        self.input_count = input_count
        self.output_count = output_count
        self._lib = ctypes.CDLL(str(path))
        double_ptr = ctypes.POINTER(ctypes.c_double)
        self._point = self._lib.dealii_ufl_pointwise_v1
        self._point.argtypes = [double_ptr, double_ptr]
        self._point.restype = ctypes.c_int
        self._batch = self._lib.dealii_ufl_batch_v1
        self._batch.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_ubyte),
                                double_ptr, double_ptr]
        self._batch.restype = ctypes.c_int

    def __call__(self, values):
        if len(values) != self.input_count:
            raise ValueError(f"Expected {self.input_count} inputs")
        inputs = (ctypes.c_double * self.input_count)(*values)
        outputs = (ctypes.c_double * self.output_count)()
        if self._point(inputs, outputs):
            raise FloatingPointError("Non-finite pointwise kernel result or invalid domain")
        return tuple(outputs)

    def evaluate_batch(self, points, *, active=None):
        """Evaluate sample-major rows. Inactive rows are skipped and return zeros."""
        size = len(points)
        if active is None:
            active = (True,) * size
        if len(active) != size or any(len(row) != self.input_count for row in points):
            raise ValueError("Batch mask or row width does not match the input")
        if not size:
            return ()
        inputs = (ctypes.c_double * (size * self.input_count))(
            *(value for row in points for value in row)
        )
        outputs = (ctypes.c_double * (size * self.output_count))()
        mask = (ctypes.c_ubyte * size)(*map(bool, active))
        if failure := self._batch(size, mask, inputs, outputs):
            raise FloatingPointError(
                f"Non-finite kernel result in batch lane {failure - 1} or invalid domain"
            )
        return tuple(
            tuple(outputs[i:i + self.output_count])
            for i in range(0, len(outputs), self.output_count)
        )


def _slot_layout(slot):
    fields = asdict(slot)
    if slot.side is None:
        del fields["side"]
    if slot.second_axis is None:
        del fields["second_axis"]
    if slot.field is None:
        del fields["field"]
    return fields


def compile_kernel(
    form: PointwiseForm | PointwiseExpression, *, cache_dir: Path, compiler: str = "c++"
) -> Kernel:
    """Compile and cache a generated header using a C++17 compiler.

    Cache keys include the pointwise layout, reference cell, dimensions,
    generated code, compiler path and version, flags, and platform. Pass
    a cache directory owned by the calling user.
    """
    header = generate_header(form)
    executable = shutil.which(compiler)
    if executable is None:
        raise FileNotFoundError(f"C++ compiler {compiler!r} was not found")
    executable = str(Path(executable).absolute())
    version = subprocess.run([executable, "--version"], check=True,
                             text=True, capture_output=True).stdout
    flags = ["-std=c++17", "-O2", "-fPIC", "-shared"]
    layout = {
        "scalar": "float64",
        "topological_dimension": form.topological_dimension,
        "geometric_dimension": form.geometric_dimension,
        "reference_cell": form.reference_cell,
        "inputs": [
            {"source": field.source, "number": field.number, "slot": _slot_layout(field.slot)}
            for field in form.inputs
        ],
        "output_count": len(form.outputs),
        "batch_layout": "sample-major",
        "point_symbol": "dealii_ufl_pointwise_v1",
        "diagnose_symbol": "dealii_ufl_diagnose_v1",
        "input_count_symbol": "dealii_ufl_input_count_v1",
        "output_count_symbol": "dealii_ufl_output_count_v1",
        "batch_symbol": "dealii_ufl_batch_v1",
    }
    if isinstance(form, PointwiseExpression):
        layout.update(version=4, kind="expression", output_shape=form.output_shape)
    else:
        layout.update(
            version=3, integral="cell", rank=form.rank,
            test_slots=[_slot_layout(slot) for slot in form.test_slots],
            trial_slots=[_slot_layout(slot) for slot in form.trial_slots],
        )
        if form.integral_type == "particle":
            layout.update(
                version=8, integral="particle", sample_layout="cell-grouped-particle",
                particle_properties=[asdict(prop) for prop in form.particle_properties],
            )
        elif form.integral_type != "cell":
            layout.update(
                version=6 if form.integral_type == "interior_facet" else 5,
                integral=form.integral_type, subdomain_id=form.subdomain_id,
                quadrature_degree=form.quadrature_degree,
            )
    if isinstance(form, PointwiseForm) and form.mixed_layout is not None:
        layout.update(version=9, mixed_layout=asdict(form.mixed_layout))
    if any(field.slot.second_axis is not None for field in form.inputs):
        layout["version"] = 7
    manifest = json.dumps(layout, sort_keys=True, indent=2) + "\n"
    key = hashlib.sha256(
        repr((manifest, header, _WRAPPER, executable, version, flags, platform.platform())).encode()
    ).hexdigest()

    cache = Path(cache_dir).resolve()
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    artifact = cache / key
    library = artifact / "kernel.so"
    manifest_path = artifact / "manifest.json"
    with (cache / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if artifact.exists():
            if (not library.is_file() or not manifest_path.is_file()
                    or manifest_path.read_text() != manifest):
                raise RuntimeError(f"Incomplete or incompatible kernel cache entry at {artifact}")
        else:
            with TemporaryDirectory(prefix="build-", dir=cache) as directory:
                build = Path(directory) / "artifact"
                build.mkdir()
                (build / "kernel.hpp").write_text(header)
                (build / "wrapper.cc").write_text(_WRAPPER)
                (build / "manifest.json").write_text(manifest)
                process = subprocess.run([executable, *flags, "wrapper.cc", "-o", "kernel.so"],
                                         cwd=build, text=True, capture_output=True)
                if process.returncode:
                    raise RuntimeError(f"C++ kernel compilation failed:\n{process.stderr}\n"
                                       f"Generated header:\n{header}")
                os.replace(build, artifact)
        return Kernel(library, len(form.inputs), len(form.outputs))
