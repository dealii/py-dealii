#ifndef PY_DEALII_LINEAR_CONSTRAINT_EQUATIONS_H
#define PY_DEALII_LINEAR_CONSTRAINT_EQUATIONS_H

#include <deal.II/base/array_view.h>
#include <deal.II/lac/affine_constraints.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py_dealii::assembly
{
  using ConstraintIndex = dealii::types::global_dof_index;
  using ConstraintEntries = std::vector<std::pair<ConstraintIndex, double>>;

  struct PendingConstraintForm;

  struct PendingLinearEquation
  {
    ConstraintEntries coefficients;
    double target;
    std::optional<ConstraintIndex> pivot;
    std::shared_ptr<const PendingConstraintForm> form;
  };

  namespace detail
  {
    struct ReducedEquation
    {
      std::map<ConstraintIndex, long double> coefficients;
      long double target = 0.;
      long double coefficient_scale = 0.;
      long double target_scale = 0.;
    };

    // The final rows and the native arithmetic are double precision. Use
    // wider intermediate arithmetic to avoid overflow in harmless scalings.
    inline constexpr long double equation_tolerance =
      64 * std::numeric_limits<double>::epsilon();

    inline void
    check_equation_range(const long double value)
    {
      if (!std::isfinite(value))
        throw std::overflow_error("linear constraint elimination produced a non-finite value");
    }

    inline double
    native_equation_value(const long double value)
    {
      if (std::abs(value) > std::numeric_limits<double>::max())
        throw std::overflow_error("the eliminated linear constraint exceeds double precision range");
      check_equation_range(value);
      return static_cast<double>(value);
    }

    inline ReducedEquation
    reduce_equation(const PendingLinearEquation &equation,
                    const dealii::AffineConstraints<double> &ordinary)
    {
      ReducedEquation row;
      row.target = equation.target;
      row.target_scale = std::abs(row.target);
      std::map<ConstraintIndex, long double> contribution_scales;
      const auto accumulate = [&](const ConstraintIndex index, const long double value) {
        auto &scale = contribution_scales[index];
        scale += std::abs(value);
        check_equation_range(scale);
        row.coefficient_scale = std::max(row.coefficient_scale, scale);
        row.coefficients[index] += value;
      };
      for (const auto &[index, weight] : equation.coefficients)
        {
          const auto coefficient = static_cast<long double>(weight);
          row.coefficient_scale = std::max(row.coefficient_scale, std::abs(coefficient));
          if (const auto *entries = ordinary.get_constraint_entries(index))
            {
              const auto lift = coefficient * ordinary.get_inhomogeneity(index);
              row.target -= lift;
              row.target_scale += std::abs(lift);
              for (const auto &[master, factor] : *entries)
                accumulate(master, coefficient * factor);
            }
          else
            accumulate(index, coefficient);
        }
      check_equation_range(row.target_scale);
      return row;
    }

    struct EquationPivot
    {
      std::size_t row;
      ConstraintIndex column;
      long double magnitude;
    };

    inline std::optional<EquationPivot>
    find_equation_pivot(const std::vector<ReducedEquation> &rows,
                        const std::size_t first,
                        const std::optional<ConstraintIndex> requested = std::nullopt)
    {
      std::optional<EquationPivot> best;
      for (std::size_t i = first; i < rows.size(); ++i)
        {
          const auto &row = rows[i];
          const auto consider = [&](const ConstraintIndex column, const long double value) {
            const auto magnitude = std::abs(value);
            if (magnitude > equation_tolerance * row.coefficient_scale &&
                (!best || magnitude > best->magnitude ||
                 (magnitude == best->magnitude && column < best->column)))
              best = EquationPivot{i, column, magnitude};
          };

          if (requested)
            {
              if (const auto entry = row.coefficients.find(*requested); entry != row.coefficients.end())
                consider(entry->first, entry->second);
            }
          else
            for (const auto &[index, value] : row.coefficients)
              consider(index, value);
        }
      return best;
    }

    inline void
    eliminate_equation_pivot(std::vector<ReducedEquation> &rows,
                             const std::size_t first,
                             const EquationPivot pivot,
                             dealii::AffineConstraints<double> &native)
    {
      std::swap(rows[first], rows[pivot.row]);
      auto &basis = rows[first];
      const auto divisor = basis.coefficients.at(pivot.column);
      basis.coefficients.erase(pivot.column);

      ConstraintEntries entries;
      entries.reserve(basis.coefficients.size());
      for (const auto &[index, weight] : basis.coefficients)
        if (const auto value = native_equation_value(-weight / divisor); value != 0.)
          entries.emplace_back(index, value);
      native.add_constraint(pivot.column, dealii::make_array_view(entries),
                            native_equation_value(basis.target / divisor));

      for (std::size_t i = first + 1; i < rows.size(); ++i)
        {
          auto &row = rows[i];
          const auto entry = row.coefficients.find(pivot.column);
          if (entry == row.coefficients.end())
            continue;
          const auto factor = entry->second / divisor;
          row.coefficients.erase(entry);
          if (factor == 0.)
            continue;
          row.coefficient_scale += std::abs(factor) * basis.coefficient_scale;
          row.target_scale += std::abs(factor) * basis.target_scale;
          check_equation_range(row.coefficient_scale);
          check_equation_range(row.target_scale);
          row.target -= factor * basis.target;
          for (const auto &[index, weight] : basis.coefficients)
            {
              auto &value = row.coefficients[index];
              value -= factor * weight;
              if (value == 0.)
                row.coefficients.erase(index);
            }
        }
    }

    [[noreturn]] inline void
    reject_dependent_equations(const std::vector<ReducedEquation> &rows, const std::size_t first)
    {
      for (std::size_t i = first; i < rows.size(); ++i)
        if (std::abs(rows[i].target) > equation_tolerance * rows[i].target_scale)
          throw std::invalid_argument("inconsistent linear constraint equations");
      throw std::invalid_argument("redundant linear constraint equation (rank deficient)");
    }
  } // namespace detail

  // Work only on temporary native rows. Callers commit them to their owning
  // constraint state after this and any additional validation succeed.
  inline void
  close_with_linear_equations(dealii::AffineConstraints<double> &rows,
                              const std::vector<PendingLinearEquation> &equations)
  {
    if (!equations.empty())
      {
        dealii::AffineConstraints<double> ordinary(rows);
        ordinary.close();
        std::vector<detail::ReducedEquation> reduced;
        reduced.reserve(equations.size());
        std::set<ConstraintIndex> requested;
        for (const auto &equation : equations)
          {
            if (equation.pivot)
              {
                if (ordinary.is_constrained(*equation.pivot))
                  throw std::invalid_argument("a requested linear constraint pivot must be an independent DoF");
                if (!requested.insert(*equation.pivot).second)
                  throw std::invalid_argument("a linear constraint pivot was requested more than once");
              }
            reduced.push_back(detail::reduce_equation(equation, ordinary));
          }

        std::size_t first = 0;
        // Reserve these columns before automatic pivot selection. Choosing the
        // strongest remaining row in each column permits necessary row swaps.
        for (const auto column : requested)
          {
            const auto pivot = detail::find_equation_pivot(reduced, first, column);
            if (!pivot)
              throw std::invalid_argument("a requested linear constraint pivot is zero or numerically unsafe");
            detail::eliminate_equation_pivot(reduced, first++, *pivot, rows);
          }
        while (first < reduced.size())
          {
            const auto pivot = detail::find_equation_pivot(reduced, first);
            if (!pivot)
              detail::reject_dependent_equations(reduced, first);
            detail::eliminate_equation_pivot(reduced, first++, *pivot, rows);
          }
      }

    rows.close();
  }
} // namespace py_dealii::assembly

#endif
