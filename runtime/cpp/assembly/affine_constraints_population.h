#ifndef PY_DEALII_AFFINE_CONSTRAINTS_POPULATION_H
#define PY_DEALII_AFFINE_CONSTRAINTS_POPULATION_H

#include "assembly/system_constraints.h"

#include <deal.II/fe/fe_q.h>

#include <cmath>
#include <unordered_set>
#include <utility>

namespace py_dealii::assembly
{
  // Adding a row creates a cycle if one of its masters depends on the row
  // index. Follow only the nonzero edges reachable from the new row.
  inline void
  check_constraint_cycle(
    const ConstraintIndex index,
    const ConstraintEntries &entries,
    const CustomConstraintRows &custom,
    const dealii::AffineConstraints<double> &hanging)
  {
    std::vector<ConstraintIndex> pending;
    const auto enqueue = [&pending](const ConstraintEntries &row) {
      for (const auto &[master, weight] : row)
        if (weight != 0.0)
          pending.push_back(master);
    };

    enqueue(entries);
    std::unordered_set<ConstraintIndex> visited;
    while (!pending.empty())
      {
        const auto master = pending.back();
        pending.pop_back();
        if (master == index)
          throw std::invalid_argument("the affine constraint would introduce a cycle");
        if (!visited.insert(master).second)
          continue;
        if (const auto row = custom.find(master); row != custom.end())
          enqueue(row->second.entries);
        else if (const auto *row = hanging.get_constraint_entries(master))
          enqueue(*row);
      }
  }

  template <typename Layout, int dim, int spacedim>
  void
  add_custom_constraint(LayoutConstraints<Layout, dim, spacedim> &state,
                        const ConstraintIndex index,
                        CustomConstraintRow row)
  {
    state.require_mutable();
    state.validate_current_layout();
    if (state.closed)
      throw std::invalid_argument("cannot populate closed constraints");
    if (state.custom_rows.count(index) || state.prescribed.count(index) ||
        state.constraints.is_constrained(index))
      throw std::invalid_argument("a constraint row already exists for the DoF");
    check_constraint_cycle(index, row.entries, state.custom_rows, state.constraints);
    state.custom_rows.emplace(index, std::move(row));
  }

  template <typename Layout, int dim, int spacedim>
  const auto &
  check_constraint_population(const LayoutConstraints<Layout, dim, spacedim> &state,
                              const Layout &layout)
  {
    if (state.closed)
      throw std::invalid_argument("cannot populate closed constraints");
    state.require_mutable();
    if (state.layout)
      {
        state.validate_current_layout();
        if (state.layout.get() != &layout)
          throw std::invalid_argument("constraints belong to another DoF handler");
      }
    const auto &dofs = layout.native();
    const auto &fe = dofs.get_fe();
    if (dynamic_cast<const dealii::FE_Q<dim, spacedim> *>(&fe) == nullptr)
      throw std::invalid_argument("explicit constraint population requires a scalar FE_Q element");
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
    for (const auto &[index, row] : state.custom_rows)
      {
        if (hanging.is_constrained(index))
          throw std::invalid_argument("a custom row conflicts with a hanging constraint");
        check_constraint_cycle(index, row.entries, state.custom_rows, hanging);
      }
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
                                const BoundaryValueMap &values,
                                const std::shared_ptr<const dealii::Mapping<dim, spacedim>> &mapping)
  {
    const auto &dofs = check_constraint_population(state, *layout);
    if (layout->layout_generation() != generation)
      throw std::invalid_argument("the DoF layout changed after boundary interpolation");
    for (const auto &[index, value] : values)
      {
        if (index >= dofs.n_dofs())
          throw std::out_of_range("the boundary DoF index is out of range");
        if (state.custom_rows.count(index))
          throw std::invalid_argument("a custom row conflicts with a Dirichlet constraint");
        if (!std::isfinite(value))
          throw std::invalid_argument("a Dirichlet value must be finite");
      }

    if (mapping && state.geometry_mapping && mapping.get() != state.geometry_mapping.get())
      throw std::invalid_argument("geometry-dependent constraints must use the same mapping");

    auto prescribed = state.prescribed;
    merge_prescribed_boundary_values(prescribed, values);
    state.prescribed.swap(prescribed);
    if (mapping)
      state.geometry_mapping = mapping;
    state.size = dofs.n_dofs();
    state.generation = generation;
    state.layout = layout;
  }

  template <typename Layout, int dim, int spacedim>
  void
  close_constraints(LayoutConstraints<Layout, dim, spacedim> &state,
                    const std::vector<PendingLinearEquation> &equations)
  {
    state.validate_current_layout();
    if (state.closed)
      return;
    state.require_mutable();

    dealii::AffineConstraints<double> closed;
    closed.copy_from(state.constraints);
    add_prescribed_boundary_values(closed, state.prescribed);
    for (const auto &[index, row] : state.custom_rows)
      closed.add_constraint(index, dealii::make_array_view(row.entries), row.inhomogeneity);
    close_with_linear_equations(closed, equations);
    if (!state.custom_rows.empty() || !state.pending_equations.empty())
      for (const auto &row : closed.get_lines())
        {
          if (!std::isfinite(row.inhomogeneity))
            throw std::overflow_error("closing constraints produced a non-finite inhomogeneity");
          for (const auto &[master, weight] : row.entries)
            if (!std::isfinite(weight))
              throw std::overflow_error("closing constraints produced a non-finite weight");
        }
    state.constraints = std::move(closed);
    state.closed = true;
    state.prescribed.clear();
    state.custom_rows.clear();
    state.pending_equations.clear();
  }
} // namespace py_dealii::assembly

#endif
