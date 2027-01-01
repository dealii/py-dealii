#ifndef PY_DEALII_ITERATION_CONTROL_H
#define PY_DEALII_ITERATION_CONTROL_H

#include <deal.II/lac/solver_control.h>

#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>

namespace py_dealii::linear
{
  struct IterationPolicy
  {
    std::optional<double> reduction;
    bool accept_max_iterations = false;
    std::optional<bool> record_history;
  };

  namespace detail
  {
    // The native cap path skips history and accepts any monitored value.
    // Record that last check and retain normal failure for non-finite values.
    class CheckedIterationNumberControl : public dealii::IterationNumberControl
    {
    public:
      using dealii::IterationNumberControl::IterationNumberControl;

      State check(const unsigned int step, const double value) override
      {
        if (!std::isfinite(value))
          return dealii::SolverControl::check(step, value);
        if (step >= max_steps())
          dealii::SolverControl::check(step, value);
        return dealii::IterationNumberControl::check(step, value);
      }
    };

    inline std::unique_ptr<dealii::SolverControl>
    make_iteration_control(const unsigned int maximum, const double tolerance,
                           const IterationPolicy &policy)
    {
      if (policy.reduction &&
          (!std::isfinite(*policy.reduction) || *policy.reduction <= 0. ||
           *policy.reduction >= 1. || policy.accept_max_iterations))
        throw std::invalid_argument("reduction must be in (0, 1) and cannot accept iteration exhaustion");

      std::unique_ptr<dealii::SolverControl> control;
      if (policy.reduction)
        control = std::make_unique<dealii::ReductionControl>(
          maximum, tolerance, *policy.reduction, false, false);
      else if (policy.accept_max_iterations)
        control = std::make_unique<CheckedIterationNumberControl>(maximum, tolerance, false, false);
      else
        control = std::make_unique<dealii::SolverControl>(maximum, tolerance, false, false);
      if (policy.record_history.value_or(false))
        control->enable_history_data();
      return control;
    }
  }
}

#endif
