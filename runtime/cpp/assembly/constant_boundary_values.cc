#include "constant_boundary_values.h"
#include "boundary_trace.h"
#include "discretization/native_types.h"

#include <deal.II/base/function_lib.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>

#include <cmath>
#include <map>
#include <stdexcept>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    std::map<dealii::types::global_dof_index, double>
    interpolate_constant_boundary_values(const DofLayout &layout,
                                         const dealii::types::boundary_id boundary,
                                         const double value,
                                         const dealii::Mapping<2> &mapping)
    {
      const auto &dofs = layout.native();
      const auto &element = dofs.get_fe();
      if (dynamic_cast<const dealii::FE_Q<2> *>(&element) == nullptr ||
          (element.degree != 1 && element.degree != 2))
        throw std::invalid_argument("boundary interpolation requires a scalar Q1 or Q2 element");
      if (!std::isfinite(value))
        throw std::invalid_argument("the prescribed boundary value must be finite");

      assembly::check_dirichlet_boundary_id(dofs.get_triangulation().get_boundary_ids(), boundary);
      layout.triangulation()->validate_mapping(mapping);

      return assembly::interpolate_boundary_trace(
        dofs, mapping, boundary, dealii::Functions::ConstantFunction<2>(value));
    }
  }

  void
  register_constant_boundary_values(nb::module_ &module)
  {
    module.def("_interpolate_constant_boundary_values",
               &interpolate_constant_boundary_values,
               nb::arg("layout"), nb::arg("boundary_id"), nb::arg("value"), nb::arg("mapping"));
  }
} // namespace py_dealii
