#pragma once

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim, int spacedim>
  class TriangulationHandle;

  template <int dim>
  void register_replicated_partition(nanobind::module_ &module,
                                    nanobind::class_<TriangulationHandle<dim, dim>> &triangulation);
}
