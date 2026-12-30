#ifndef PY_DEALII_AFFINE_CONSTRAINTS_POPULATION_H
#define PY_DEALII_AFFINE_CONSTRAINTS_POPULATION_H

#include "assembly/system_constraints.h"

#include <deal.II/fe/fe_q.h>

#include <cmath>
#include <utility>

namespace py_dealii::assembly
{
  template <typename Layout, int dim, int spacedim>
  const auto &
  check_constraint_population(const LayoutConstraints<Layout, dim, spacedim> &state,
                              const Layout &layout)
  {
    if (state.closed)
      throw std::invalid_argument("cannot populate closed constraints");
    if (state.layout)
      {
        state.validate_current_layout();
        if (state.layout.get() != &layout)
          throw std::invalid_argument("constraints belong to another DoF handler");
      }
    const auto &dofs = layout.native();
    const auto &fe = dofs.get_fe();
    if (dynamic_cast<const dealii::FE_Q<dim, spacedim> *>(&fe) == nullptr ||
        fe.degree < 1 || fe.degree > 2)
      throw std::invalid_argument("explicit constraint population requires scalar Q1 or Q2");
    return dofs;
  }

  template <typename Layout, int dim, int spacedim>
  void
  populate_hanging_constraints(LayoutConstraints<Layout, dim, spacedim> &state,
                               const std::shared_ptr<Layout> &layout)
  {
    const auto &dofs = check_constraint_population(state, *layout);
    dealii::AffineConstraints<double> hanging;
    dealii::DoFTools::make_hanging_node_constraints(dofs, hanging);
    state.constraints = std::move(hanging);
    state.size = dofs.n_dofs();
    state.generation = layout->layout_generation();
    state.layout = layout;
  }

  template <typename Layout, int dim, int spacedim>
  void
  populate_boundary_constraints(LayoutConstraints<Layout, dim, spacedim> &state,
                                const std::shared_ptr<Layout> &layout,
                                const std::uint64_t generation,
                                const BoundaryValueMap &values)
  {
    const auto &dofs = check_constraint_population(state, *layout);
    if (layout->layout_generation() != generation)
      throw std::invalid_argument("the DoF layout changed after boundary interpolation");
    for (const auto &[index, value] : values)
      {
        if (index >= dofs.n_dofs())
          throw std::out_of_range("the boundary DoF index is out of range");
        if (!std::isfinite(value))
          throw std::invalid_argument("a Dirichlet value must be finite");
      }

    auto prescribed = state.prescribed;
    merge_prescribed_boundary_values(prescribed, values);
    state.prescribed.swap(prescribed);
    state.size = dofs.n_dofs();
    state.generation = generation;
    state.layout = layout;
  }

  template <typename Layout, int dim, int spacedim>
  void
  close_constraints(LayoutConstraints<Layout, dim, spacedim> &state)
  {
    state.validate_current_layout();
    if (state.closed)
      return;

    dealii::AffineConstraints<double> closed;
    closed.copy_from(state.constraints);
    add_prescribed_boundary_values(closed, state.prescribed);
    closed.close();
    state.constraints = std::move(closed);
    state.prescribed.clear();
    state.closed = true;
  }
} // namespace py_dealii::assembly

#endif
