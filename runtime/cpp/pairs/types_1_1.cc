#include "discretization/native_types.templates.h"

namespace py_dealii
{
  template <>
  void
  TriangulationHandle<1, 1>::hyper_cube(const double left, const double right, const bool colorize)
  {
    if (!(left < right) || !std::isfinite(right - left))
      throw std::invalid_argument("hyper_cube needs finite bounds with left < right");

    subdivided_hyper_rectangle({1}, {{left}}, {{right}}, colorize);
  }

  template <>
  bool
  TriangulationHandle<1, 1>::has_affine_cells() const
  {
    native_reference_cell();
    return true;
  }

  template class TriangulationHandle<1, 1>;
  template class DofLayoutHandle<1, 1>;
} // namespace py_dealii
