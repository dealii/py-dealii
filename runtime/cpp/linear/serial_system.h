#ifndef PY_DEALII_SERIAL_SYSTEM_H
#define PY_DEALII_SERIAL_SYSTEM_H

#include <deal.II/base/config.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace py_dealii::linear
{
  enum class LinearTermination
  {
    solved,
    backend_unavailable,
    factorization_failed,
    solve_failed,
    non_finite_result
  };

  struct LinearSolveReport
  {
    LinearTermination     termination;
    std::optional<double> residual_norm;
  };

  class LinearSolveError : public std::runtime_error
  {
  public:
    LinearSolveError(const char *message, const LinearSolveReport report)
      : std::runtime_error(message)
      , report(report)
    {}

    const LinearSolveReport report;
  };

  /**
   * Solve an assembled full-size serial system. Report the algebraic L2
   * residual before applying constraints. Store the reconstructed field in
   * solution only after both solution and constraint distribution succeed.
   */
  inline LinearSolveReport
  solve_serial(const dealii::SparseMatrix<double>      &matrix,
               const dealii::Vector<double>            &rhs,
               const dealii::AffineConstraints<double> &constraints,
               const std::string_view                   backend,
               dealii::Vector<double>                  &solution)
  {
    if (backend != "umfpack" && backend != "gmres")
      throw std::invalid_argument(
        "Unsupported serial linear solver. Select 'umfpack' or 'gmres'.");
    if (matrix.m() == 0 || matrix.m() != matrix.n() || matrix.m() != rhs.size())
      throw std::invalid_argument("Expected a nonempty square matrix and matching RHS");
    if (!constraints.is_closed())
      throw std::invalid_argument("The system constraints must be closed");

    // Work privately: neither a failed iteration nor reconstruction may publish
    // a partial field. The initial guess is independent of the caller's vector.
    dealii::Vector<double> candidate(rhs.size());
    const double tolerance = std::max(1e-14, 1e-12 * rhs.l2_norm());
    auto failure = LinearTermination::solve_failed;
    try
      {
        if (backend == "gmres")
          {
            dealii::SolverControl control(1000, tolerance, false, false);
            dealii::SolverGMRES<dealii::Vector<double>> solver(control);
            solver.solve(matrix, candidate, rhs, dealii::PreconditionIdentity());
          }
        else
          {
#ifdef DEAL_II_WITH_UMFPACK
            dealii::SparseDirectUMFPACK inverse;
            failure = LinearTermination::factorization_failed;
            inverse.initialize(matrix);
            failure = LinearTermination::solve_failed;
            candidate = rhs;
            inverse.solve(candidate);
#else
            throw LinearSolveError(
              "This deal.II build has no UMFPACK support. Select backend=\"gmres\" "
              "explicitly, or rebuild deal.II with DEAL_II_WITH_UMFPACK=ON. "
              "No automatic fallback is performed.",
              {LinearTermination::backend_unavailable, std::nullopt});
#endif
          }
      }
    catch (const dealii::ExceptionBase &error)
      {
        throw LinearSolveError(error.what(), {failure, std::nullopt});
      }
    dealii::Vector<double> residual(rhs.size());
    const double residual_norm = matrix.residual(residual, candidate, rhs);
    if (!std::isfinite(residual_norm))
      throw LinearSolveError("The linear solve produced a non-finite residual",
                             {LinearTermination::non_finite_result, std::nullopt});

    // Check the actual assembled-system residual as well as GMRES's internal
    // estimate. Constraints reconstruct a different vector, so check first.
    if (backend == "gmres" && residual_norm > tolerance)
      throw LinearSolveError("GMRES did not meet the assembled-system residual tolerance",
                             {LinearTermination::solve_failed, residual_norm});

    try
      {
        constraints.distribute(candidate);
      }
    catch (const dealii::ExceptionBase &error)
      {
        throw LinearSolveError(error.what(),
                               {LinearTermination::solve_failed, residual_norm});
      }
    for (const double value : candidate)
      if (!std::isfinite(value))
        throw LinearSolveError("The reconstructed solution contains a non-finite value",
                               {LinearTermination::non_finite_result, residual_norm});
    solution.swap(candidate);
    return {LinearTermination::solved, residual_norm};
  }
} // namespace py_dealii::linear

#endif
