#ifndef PY_DEALII_TRIANGULATION_MANIFOLD_BINDINGS_H
#define PY_DEALII_TRIANGULATION_MANIFOLD_BINDINGS_H

#include "native_types.h"

#include <nanobind/nanobind.h>

namespace py_dealii
{
  void
  register_triangulation_manifolds(nanobind::module_ &module,
                                   nanobind::class_<Mesh> &triangulation);
} // namespace py_dealii

#endif
