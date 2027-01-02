#ifndef PY_DEALII_AFFINE_CONSTRAINTS_MERGE_H
#define PY_DEALII_AFFINE_CONSTRAINTS_MERGE_H

#include "assembly/system_constraints.h"

#include <cmath>

namespace py_dealii::assembly
{
  using MergeConflictBehavior = dealii::AffineConstraints<double>::MergeConflictBehavior;

  template <typename State>
  dealii::AffineConstraints<double>
  open_merge_operand(const State &state)
  {
    dealii::AffineConstraints<double> rows(state.constraints.get_locally_owned_indices(),
                                           state.constraints.get_local_lines());
    for (const auto &row : state.constraints.get_lines())
      rows.add_constraint(row.index, dealii::make_array_view(row.entries), row.inhomogeneity);
    add_prescribed_boundary_values(rows, state.prescribed);
    for (const auto &[index, row] : state.custom_rows)
      rows.add_constraint(index, dealii::make_array_view(row.entries), row.inhomogeneity);
    return rows;
  }

  inline void
  validate_merged_weights(const dealii::AffineConstraints<double> &rows)
  {
    for (const auto &row : rows.get_lines())
      {
        if (!std::isfinite(row.inhomogeneity))
          throw std::overflow_error("merging constraints produced a non-finite inhomogeneity");
        for (const auto &[index, weight] : row.entries)
          if (!std::isfinite(weight))
            throw std::overflow_error("merging constraints produced a non-finite weight");
      }
  }

  inline void
  validate_merged_cycles(const dealii::AffineConstraints<double> &rows)
  {
    // Check once in O(rows + entries) before native close(), which assumes an acyclic graph.
    std::unordered_map<ConstraintIndex, std::size_t> incoming;
    incoming.reserve(rows.n_constraints());
    for (const auto &row : rows.get_lines())
      incoming.emplace(row.index, 0);
    for (const auto &row : rows.get_lines())
      for (const auto &[master, weight] : row.entries)
        if (const auto entry = incoming.find(master); weight != 0.0 && entry != incoming.end())
          ++entry->second;

    std::vector<ConstraintIndex> ready;
    for (const auto &[index, count] : incoming)
      if (count == 0)
        ready.push_back(index);
    for (std::size_t i = 0; i < ready.size(); ++i)
      for (const auto &[master, weight] : *rows.get_constraint_entries(ready[i]))
        if (const auto entry = incoming.find(master); weight != 0.0 && entry != incoming.end())
          if (--entry->second == 0)
            ready.push_back(master);
    if (ready.size() != incoming.size())
      throw std::invalid_argument("merging the affine constraints would introduce a cycle");
  }

  template <typename State, typename ResolveEquations>
  void
  merge_constraints(State &receiver,
                    const State &source,
                    const MergeConflictBehavior conflict_behavior,
                    const bool allow_different_local_lines,
                    const ResolveEquations &resolve_equations)
  {
    receiver.require_mutable();
    receiver.validate_current_layout();
    source.validate_current_layout();
    if (receiver.layout.get() != source.layout.get())
      throw std::invalid_argument("constraints belong to different DoF handlers");
    if (receiver.mg_level != source.mg_level)
      throw std::invalid_argument("constraints belong to different DoF index spaces");
    if (receiver.geometry_mapping && source.geometry_mapping &&
        receiver.geometry_mapping.get() != source.geometry_mapping.get())
      throw std::invalid_argument("constraints use different geometry-dependent mappings");

    const auto geometry = receiver.geometry_mapping ? receiver.geometry_mapping : source.geometry_mapping;
    if (geometry)
      receiver.layout->triangulation()->validate_mapping_compatibility(*geometry);

    auto rows = open_merge_operand(receiver);
    const auto extra = open_merge_operand(source);
    if (!allow_different_local_lines && rows.get_local_lines() != extra.get_local_lines())
      throw std::invalid_argument("constraints have different locally stored index sets");
    if (conflict_behavior == MergeConflictBehavior::no_conflicts_allowed)
      for (const auto &row : extra.get_lines())
        if (rows.is_constrained(row.index))
          throw std::invalid_argument("a constraint row exists for the same DoF on both sides");

    // Operate on owned temporary rows, including for self-merge.
    rows.merge(extra, conflict_behavior, allow_different_local_lines);
    validate_merged_weights(rows);
    validate_merged_cycles(rows);

    auto pending = receiver.pending_equations;
    pending.insert(pending.end(), source.pending_equations.begin(), source.pending_equations.end());
    CustomConstraintRows open_rows;
    if (receiver.closed)
      {
        resolve_equations(pending);
        receiver.validate_current_layout();
        close_with_linear_equations(rows, pending);
        validate_merged_weights(rows);
        pending.clear();
      }
    else
      {
        // Keep ordinary merged rows separate from hanging rows that may be populated later.
        open_rows.reserve(rows.n_constraints());
        for (const auto &row : rows.get_lines())
          open_rows.emplace(row.index, CustomConstraintRow{row.entries, row.inhomogeneity});
        rows = dealii::AffineConstraints<double>(rows.get_locally_owned_indices(), rows.get_local_lines());
      }

    receiver.constraints = std::move(rows);
    receiver.prescribed.clear();
    receiver.custom_rows.swap(open_rows);
    receiver.pending_equations.swap(pending);
    if (!receiver.mapping)
      receiver.mapping = source.mapping;
    receiver.geometry_mapping = geometry;
  }
} // namespace py_dealii::assembly

#endif
