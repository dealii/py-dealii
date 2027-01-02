#ifndef PY_DEALII_MATRIX_CREATOR_BINDINGS_H
#define PY_DEALII_MATRIX_CREATOR_BINDINGS_H

#include "assembly/constrained_scatter.h"
#include "assembly/field_mapping.h"
#include "discretization/quadrature_rule.h"

#include <deal.II/distributed/tria_base.h>
#include <deal.II/numerics/matrix_creator.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>

namespace py_dealii::assembly
{
  inline void
  register_matrix_creator(nanobind::module_ &module)
  {
    using namespace nanobind::literals;
    using Layout = DofLayoutHandle<2, 2>;
    using Mapping = dealii::Mapping<2>;
    using Matrix = SparseOperator<Layout>;

    module.def("_create_scalar_matrix",
               [](const std::shared_ptr<Layout> &layout,
                  const QuadratureRule &rule,
                  const Mapping *mapping_override,
                  const bool laplace) {
                 const auto &dofs = layout->native();
                 const auto &tria = dofs.get_triangulation();
                 if (dynamic_cast<const dealii::parallel::TriangulationBase<2> *>(&tria))
                   throw std::invalid_argument("MatrixCreator requires a serial triangulation");
                 if (dynamic_cast<const dealii::FE_Q<2> *>(&dofs.get_fe()) == nullptr)
                   throw std::invalid_argument("MatrixCreator requires a scalar continuous FE_Q element");

                 const auto &mapping = mapping_override ? *mapping_override :
                   dealii::get_default_linear_mapping(tria);
                 validate_field_mapping(*layout, mapping);
                 const auto quadrature = resolve_quadrature(
                   layout->triangulation()->native_reference_cell(), rule);

                 dealii::AffineConstraints<double> constraints;
                 constraints.close();
                 auto result = std::make_shared<Matrix>(layout, constraints, BoundaryTreatment::raw);
                 if (laplace)
                   dealii::MatrixCreator::create_laplace_matrix(mapping, dofs, quadrature,
                                                               result->entries);
                 else
                   dealii::MatrixCreator::create_mass_matrix(mapping, dofs, quadrature,
                                                             result->entries);
                 return result;
               },
               "layout"_a, "quadrature"_a, "mapping"_a.none(), "laplace"_a);
  }
} // namespace py_dealii::assembly

#endif
