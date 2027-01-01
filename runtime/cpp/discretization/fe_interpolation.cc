#include "fe_interpolation.h"

#include "native_types.h"

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
// Include the definitions for dimension pairs not instantiated by the SDK.
#include <deal.II/fe/fe_tools.templates.h>
#include <deal.II/fe/fe_tools_interpolate.templates.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>

#include <nanobind/stl/vector.h>

#include <stdexcept>
#include <vector>

namespace py_dealii
{
  namespace
  {
    template <int dim, int spacedim>
    void check_element(const dealii::FiniteElement<dim, spacedim> &element)
    {
      if (!dynamic_cast<const dealii::FE_Q<dim, spacedim> *>(&element) ||
          (element.degree != 1 && element.degree != 2))
        throw std::invalid_argument("same-mesh interpolation requires scalar continuous FE_Q(1) or FE_Q(2)");
    }

    template <int dim, int spacedim, bool difference>
    std::vector<double>
    interpolate_field(const DofLayoutHandle<dim, spacedim> &source,
                      const std::vector<double> &values,
                      const DofLayoutHandle<dim, spacedim> &target)
    {
      const auto &from = source.native();
      const auto &to = target.native();
      if (source.triangulation().get() != target.triangulation().get())
        throw std::invalid_argument("same-mesh interpolation requires the same triangulation");
      check_element(from.get_fe());
      check_element(to.get_fe());
      if (values.size() != from.n_dofs())
        throw std::invalid_argument("source values must match the source DoF layout");

      dealii::AffineConstraints<double> from_constraints, to_constraints;
      dealii::DoFTools::make_hanging_node_constraints(from, from_constraints);
      dealii::DoFTools::make_hanging_node_constraints(to, to_constraints);
      from_constraints.close();
      to_constraints.close();
      dealii::Vector<double> input(values.begin(), values.end());
      from_constraints.distribute(input);

      dealii::Vector<double> result(difference ? from.n_dofs() : to.n_dofs());
      if constexpr (difference)
        dealii::FETools::interpolation_difference(from, from_constraints, input,
                                                  to, to_constraints, result);
      else
        dealii::FETools::interpolate(from, input, to, to_constraints, result);
      return {result.begin(), result.end()};
    }
  }

  template <int dim, int spacedim>
  void register_fe_interpolation(nanobind::module_ &module)
  {
    using namespace nanobind::literals;
    module.def("_interpolate_field", &interpolate_field<dim, spacedim, false>,
               "source"_a, "values"_a, "target"_a);
    module.def("_interpolation_difference", &interpolate_field<dim, spacedim, true>,
               "source"_a, "values"_a, "target"_a);
  }

#define PY_DEALII_PAIR(dim, spacedim) \
  template void register_fe_interpolation<dim, spacedim>(nanobind::module_ &);
#include "native_pairs.inc"
#undef PY_DEALII_PAIR
}
