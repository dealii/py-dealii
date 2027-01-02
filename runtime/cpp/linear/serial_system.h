#ifndef PY_DEALII_SERIAL_SYSTEM_H
#define PY_DEALII_SERIAL_SYSTEM_H

#include "linear/block_ssor.h"
#include "iteration_control.h"
#include "linear/solver_data.h"

#include <deal.II/base/config.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace py_dealii::linear
{
  enum class LinearTermination
  {
    solved,
    accepted_iteration_limit,
    backend_unavailable,
    factorization_failed,
    solve_failed,
    non_finite_result,
    incompatible_matrix,
    iteration_limit,
    residual_tolerance_not_met
  };

  struct CGOptions
  {
    std::string_view      preconditioner = "ssor";
    std::optional<double> omega;
    double                rtol = 1e-6;
    double                atol = 0.0;
    unsigned int          max_iterations = 1000;
  };

  struct GMRESOptions
  {
    std::string_view       preconditioner = "identity";
    std::optional<double>  omega;
    double                 rtol = 1e-12;
    double                 atol = 1e-14;
    unsigned int           max_iterations = 1000;
    std::shared_ptr<BlockSSORSetup> block_ssor = nullptr;
  };

  struct RichardsonOptions
  {
    std::string_view preconditioner = "identity";
    std::optional<double> omega = std::nullopt;
    double rtol = 0.0;
    double atol = 1e-12;
    unsigned int max_iterations = 1000;
    std::shared_ptr<BlockSSORSetup> block_ssor = nullptr;
  };

  struct SerialSolveOptions
  {
    std::string_view            backend;
    std::optional<CGOptions>    cg = std::nullopt;
    std::optional<GMRESOptions> gmres = std::nullopt;
    std::optional<SolverData> additional_data = std::nullopt;
    std::optional<unsigned int> max_basis_size = std::nullopt;
    IterationPolicy iteration_policy;
    std::optional<RichardsonOptions> richardson = std::nullopt;
  };

  struct LinearSolveReport
  {
    LinearTermination     termination = LinearTermination::solve_failed;
    unsigned int          iterations = 0;
    std::optional<double> residual_norm;
    std::optional<double> monitored_residual_norm;
    std::optional<double> free_residual_norm;
    std::optional<double> residual_tolerance;
    std::optional<double> initial_algebraic_residual_norm;
    std::optional<SolverData> additional_data;
    std::optional<BlockSSORData> preconditioner_additional_data;
    std::optional<std::vector<double>> residual_history;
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

  namespace detail
  {
    inline void
    validate_cg_options(const CGOptions &options)
    {
      if (options.preconditioner != "identity" && options.preconditioner != "ssor")
        throw std::invalid_argument("CG preconditioner must be 'identity' or 'ssor'");
      if (options.omega)
        {
          if (options.preconditioner != "ssor")
            throw std::invalid_argument("omega requires the SSOR preconditioner");
          if (!std::isfinite(*options.omega) || *options.omega <= 0 || *options.omega >= 2)
            throw std::invalid_argument("SSOR requires 0 < omega < 2");
        }
      if (!std::isfinite(options.atol) || options.atol < 0 ||
          !std::isfinite(options.rtol) || options.rtol < 0)
        throw std::invalid_argument("CG atol and rtol must be finite and nonnegative");
      if (options.max_iterations == 0 ||
          options.max_iterations > static_cast<unsigned int>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("CG max_iterations must be a positive signed 32-bit integer");
    }

    inline void
    validate_gmres_options(const GMRESOptions &options)
    {
      if (options.preconditioner != "identity" && options.preconditioner != "jacobi" &&
          options.preconditioner != "block_ssor")
        throw std::invalid_argument("GMRES preconditioner must be 'identity', 'jacobi' or 'block_ssor'");
      if ((options.preconditioner == "block_ssor") != bool(options.block_ssor))
        throw std::invalid_argument("GMRES BlockSSOR requires its matching preconditioner setup");
      if (options.omega)
        {
          if (options.preconditioner != "jacobi")
            throw std::invalid_argument("omega requires the Jacobi preconditioner");
          if (!std::isfinite(*options.omega) || *options.omega <= 0)
            throw std::invalid_argument("Jacobi omega must be finite and positive");
        }
      if (!std::isfinite(options.atol) || options.atol < 0 ||
          !std::isfinite(options.rtol) || options.rtol < 0)
        throw std::invalid_argument("GMRES atol and rtol must be finite and nonnegative");
      if (options.max_iterations == 0 ||
          options.max_iterations > static_cast<unsigned int>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("GMRES max_iterations must be a positive signed 32-bit integer");
    }

    inline void
    validate_richardson_options(const RichardsonOptions &options)
    {
      if (options.preconditioner != "identity" && options.preconditioner != "block_ssor")
        throw std::invalid_argument("Richardson preconditioner must be 'identity' or 'block_ssor'");
      if ((options.preconditioner == "block_ssor") != bool(options.block_ssor))
        throw std::invalid_argument("Richardson BlockSSOR requires its matching preconditioner setup");
      if (options.omega)
        throw std::invalid_argument("Richardson preconditioner relaxation requires BlockSSOR");
      if (!std::isfinite(options.atol) || options.atol < 0 ||
          !std::isfinite(options.rtol) || options.rtol < 0)
        throw std::invalid_argument("Richardson atol and rtol must be finite and nonnegative");
      if (options.max_iterations == 0 ||
          options.max_iterations > static_cast<unsigned int>(std::numeric_limits<int>::max()))
        throw std::invalid_argument(
          "Richardson max_iterations must be a positive signed 32-bit integer");
    }

    inline double
    jacobi_entry(const dealii::SparseMatrix<double> &matrix,
                 const dealii::types::global_dof_index row,
                 const double omega)
    {
      const double diagonal = matrix.el(row, row);
      if (!std::isfinite(diagonal) || diagonal == 0)
        throw std::invalid_argument("Jacobi requires finite nonzero diagonal entries");
      const double scale = omega / diagonal;
      if (!std::isfinite(scale) || scale == 0)
        throw std::invalid_argument("Jacobi diagonal scaling underflows or overflows");
      return diagonal;
    }

    inline void
    check_cg_matrix(const dealii::SparseMatrix<double> &matrix, LinearSolveReport report)
    {
      report.termination = LinearTermination::incompatible_matrix;
      for (dealii::types::global_dof_index i = 0; i < matrix.m(); ++i)
        if (!std::isfinite(matrix.el(i, i)) || matrix.el(i, i) <= 0)
          throw LinearSolveError("CG requires a matrix with finite, positive diagonal entries",
                                 report);

      // Allow roundoff in symmetric assembly, scaled by the local diagonal.
      const double roundoff = 64 * std::numeric_limits<double>::epsilon();
      for (const auto &entry : matrix)
        {
          const double a = entry.value();
          const double transpose = matrix.el(entry.column(), entry.row());
          const double scale = (roundoff * std::sqrt(matrix.diag_element(entry.row()))) *
                               std::sqrt(matrix.diag_element(entry.column()));
          if (!std::isfinite(a) || !std::isfinite(transpose) ||
              std::abs(a - transpose) > scale)
            throw LinearSolveError("CG requires a finite, symmetric positive definite matrix",
                                   report);
        }
    }

    class NonPositiveCurvature : public std::runtime_error
    {
    public:
      NonPositiveCurvature()
        : std::runtime_error("CG encountered non-positive or non-finite search curvature")
      {}
    };

    // SolverCG assumes positive curvature when dividing by p^T A p.
    struct CheckedCGMatrix
    {
      const dealii::SparseMatrix<double> &matrix;
      const dealii::Vector<double>       &iterate;

      void
      vmult(dealii::Vector<double> &dst, const dealii::Vector<double> &src) const
      {
        matrix.vmult(dst, src);
        // SolverCG also multiplies the iterate to form the initial residual.
        // Only matrix products with search directions require positive curvature.
        if (&src == &iterate)
          return;
        const double curvature = src * dst;
        if (!std::isfinite(curvature) || curvature <= 0)
          throw NonPositiveCurvature();
      }
    };
  } // namespace detail

  inline SolverData
  effective_solver_data(const SerialSolveOptions &options)
  {
    const bool cg = options.backend == "cg";
    const bool gmres = options.backend == "gmres";
    const bool richardson = options.backend == "richardson";
    if (options.additional_data)
      {
        const auto &data = *options.additional_data;
        if ((cg && !std::holds_alternative<CGData>(data)) ||
            (gmres && !std::holds_alternative<GMRESData>(data)) ||
            (richardson && !std::holds_alternative<RichardsonData>(data)) ||
            (!cg && !gmres && !richardson && !std::holds_alternative<UMFPACKData>(data)))
          throw std::invalid_argument("additional_data does not match the selected linear solver");
      }
    if (options.max_basis_size && (!gmres || options.additional_data))
      throw std::invalid_argument("max_basis_size requires GMRES without explicit additional_data");
    if (cg)
      return options.additional_data ? std::get<CGData>(*options.additional_data) : CGData{};
    if (richardson)
      {
        const auto data = options.additional_data ?
          std::get<RichardsonData>(*options.additional_data) : RichardsonData{};
        if (!std::isfinite(data.omega))
          throw std::invalid_argument("Richardson omega must be finite");
        return data;
      }
    if (!gmres)
      return UMFPACKData{};

    GMRESData data;
    if (options.additional_data)
      data = std::get<GMRESData>(*options.additional_data);
    else
      {
        if (options.gmres && options.gmres->preconditioner != "identity")
          data.use_default_residual = false;
        if (options.max_basis_size)
          data.max_basis_size = *options.max_basis_size;
      }
    if (data.max_basis_size == 0 ||
        data.max_basis_size > static_cast<unsigned int>(std::numeric_limits<int>::max()) - 2)
      throw std::invalid_argument("GMRES max_basis_size must be positive and fit the native Krylov workspace");
    return data;
  }

  inline std::vector<double>
  jacobi_diagonal(const dealii::SparseMatrix<double> &matrix, const double omega)
  {
    if (!std::isfinite(omega) || omega <= 0)
      throw std::invalid_argument("Jacobi omega must be finite and positive");
    if (matrix.m() == 0 || matrix.m() != matrix.n())
      throw std::invalid_argument("Jacobi requires a nonempty square matrix");
    std::vector<double> diagonal;
    diagonal.reserve(matrix.m());
    for (dealii::types::global_dof_index i = 0; i < matrix.m(); ++i)
      diagonal.push_back(detail::jacobi_entry(matrix, i, omega));
    return diagonal;
  }

  /**
   * Solve an assembled full-size serial system. Monitor the native iterative
   * criterion and recompute the algebraic L2 residual before reconstruction.
   * Check the free rows after distribution, and publish only a complete field.
   */
  inline LinearSolveReport
  solve_serial(const dealii::SparseMatrix<double>      &matrix,
               const dealii::Vector<double>            &rhs,
               const dealii::AffineConstraints<double> &constraints,
               const SerialSolveOptions                &options,
               dealii::Vector<double>                  &solution,
               const dealii::Vector<double>            *initial_field = nullptr)
  {
    const bool cg = options.backend == "cg";
    const bool gmres = options.backend == "gmres";
    const bool richardson = options.backend == "richardson";
    if (!cg && !gmres && !richardson && options.backend != "umfpack")
      throw std::invalid_argument(
        "Unsupported serial linear solver. Select 'umfpack', 'gmres', 'cg' or 'richardson'.");
    if (!cg && options.cg)
      throw std::invalid_argument("CG controls require solver='cg'");
    if (!gmres && options.gmres)
      throw std::invalid_argument("GMRES controls require solver='gmres'");
    if (!richardson && options.richardson)
      throw std::invalid_argument("Richardson controls require solver='richardson'");
    if (!cg && initial_field)
      throw std::invalid_argument("An initial field requires solver='cg'");
    if (matrix.m() == 0 || matrix.m() != matrix.n() || matrix.m() != rhs.size())
      throw std::invalid_argument("Expected a nonempty square matrix and matching RHS");
    if (!constraints.is_closed())
      throw std::invalid_argument("The system constraints must be closed");
    if (initial_field &&
        (initial_field->size() != rhs.size() ||
         !std::all_of(initial_field->begin(), initial_field->end(),
                      [](const double value) { return std::isfinite(value); })))
      throw std::invalid_argument("The current Function must have matching, finite values");

    LinearSolveReport report;
    report.additional_data = effective_solver_data(options);
    const auto cg_options = options.cg.value_or(CGOptions{});
    const auto gmres_options = options.gmres.value_or(GMRESOptions{});
    const auto richardson_options = options.richardson.value_or(RichardsonOptions{});
    const bool unpreconditioned_target = !richardson ||
      !std::get<RichardsonData>(*report.additional_data).use_preconditioned_residual;
    const auto cap = cg ? cg_options.max_iterations :
      gmres ? gmres_options.max_iterations : richardson_options.max_iterations;
    std::unique_ptr<dealii::SolverControl> control;
    const auto &policy = options.iteration_policy;
    if (!cg && !gmres && !richardson && (policy.reduction || policy.accept_max_iterations ||
                                        policy.record_history.has_value()))
      throw std::invalid_argument("iteration policies require CG, GMRES or Richardson");
    if (policy.record_history.has_value())
      report.residual_history.emplace();
    if (cg || gmres || richardson)
      {
        const double rhs_norm = rhs.l2_norm();
        if (cg)
          {
            detail::validate_cg_options(cg_options);
            report.residual_tolerance = std::max(cg_options.atol, cg_options.rtol * rhs_norm);
            if (!std::isfinite(rhs_norm) || !std::isfinite(*report.residual_tolerance))
              {
                report.residual_tolerance.reset();
                report.termination = LinearTermination::non_finite_result;
                throw LinearSolveError("CG requires a finite RHS norm and residual tolerance",
                                       report);
              }
            detail::check_cg_matrix(matrix, report);
            report.initial_algebraic_residual_norm = rhs_norm;
          }
        else if (gmres)
          {
            detail::validate_gmres_options(gmres_options);
            if (gmres_options.block_ssor)
              report.preconditioner_additional_data = gmres_options.block_ssor->settings();
            report.residual_tolerance = std::max(gmres_options.atol, gmres_options.rtol * rhs_norm);
            if (!std::isfinite(rhs_norm) || !std::isfinite(*report.residual_tolerance))
              {
                report.residual_tolerance.reset();
                report.termination = LinearTermination::non_finite_result;
                throw LinearSolveError("GMRES requires a finite RHS norm and residual tolerance", report);
              }
          }
        else
          {
            detail::validate_richardson_options(richardson_options);
            if (richardson_options.block_ssor)
              report.preconditioner_additional_data = richardson_options.block_ssor->settings();
            report.residual_tolerance =
              std::max(richardson_options.atol, richardson_options.rtol * rhs_norm);
            if (!std::isfinite(rhs_norm) || !std::isfinite(*report.residual_tolerance))
              {
                report.residual_tolerance.reset();
                report.termination = LinearTermination::non_finite_result;
                throw LinearSolveError(
                  "Richardson requires a finite RHS norm and residual tolerance", report);
              }
          }
        report.initial_algebraic_residual_norm = rhs_norm;
        control = detail::make_iteration_control(cap, *report.residual_tolerance, policy);
      }

    // Work privately until the reconstructed result has passed all checks.
    dealii::Vector<double> candidate(rhs.size()), residual(rhs.size());
    if (initial_field)
      {
        candidate = *initial_field;
        // Joint constrained assembly has already lifted the free RHS. Each
        // eliminated slot solves its own diagonal placeholder equation.
        for (const auto &line : constraints.get_lines())
          candidate[line.index] = rhs[line.index] / matrix.diag_element(line.index);
        matrix.vmult(residual, candidate);
        residual.sadd(-1., 1., rhs);
        const double value = residual.l2_norm();
        if (!std::isfinite(value))
          {
            report.termination = LinearTermination::non_finite_result;
            throw LinearSolveError("CG requires a finite initial algebraic residual", report);
          }
        report.initial_algebraic_residual_norm = value;
      }
    const auto record_monitor = [&]() {
      if (control && control->last_step() != dealii::numbers::invalid_unsigned_int)
        {
          report.iterations = control->last_step();
          const double value = control->last_value();
          if (std::isfinite(value))
            report.monitored_residual_norm = value;
          if (policy.record_history.value_or(false))
            report.residual_history = control->get_history_data();
          if (policy.reduction)
            {
              const auto initial = richardson ? control->initial_value() :
                *report.initial_algebraic_residual_norm;
              report.residual_tolerance = std::max(*report.residual_tolerance,
                                                  *policy.reduction * initial);
            }
        }
    };
    const auto record_residual = [&]() {
      const double value = matrix.residual(residual, candidate, rhs);
      if (std::isfinite(value))
        report.residual_norm = value;
    };

    try
      {
        if (cg)
          {
            using Matrix = dealii::SparseMatrix<double>;
            const detail::CheckedCGMatrix checked{matrix, candidate};
            dealii::SolverCG<dealii::Vector<double>> solver(
              *control, std::get<CGData>(*report.additional_data));
            if (cg_options.preconditioner == "ssor")
              {
                dealii::PreconditionSSOR<Matrix> preconditioner;
                preconditioner.initialize(matrix, cg_options.omega.value_or(1.2));
                solver.solve(checked, candidate, rhs, preconditioner);
              }
            else
              solver.solve(checked, candidate, rhs, dealii::PreconditionIdentity());
          }
        else if (gmres)
          {
            using Solver = dealii::SolverGMRES<dealii::Vector<double>>;
            Solver solver(*control, std::get<GMRESData>(*report.additional_data));
            if (gmres_options.block_ssor)
              solver.solve(matrix, candidate, rhs, gmres_options.block_ssor->prepare(matrix));
            else if (gmres_options.preconditioner == "jacobi")
              {
                const double omega = gmres_options.omega.value_or(1.0);
                for (dealii::types::global_dof_index i = 0; i < matrix.m(); ++i)
                  detail::jacobi_entry(matrix, i, omega);
                dealii::PreconditionJacobi<dealii::SparseMatrix<double>> preconditioner;
                preconditioner.initialize(matrix, omega);
                solver.solve(matrix, candidate, rhs, preconditioner);
              }
            else
              solver.solve(matrix, candidate, rhs, dealii::PreconditionIdentity());
          }
        else if (richardson)
          {
            dealii::SolverRichardson<dealii::Vector<double>> solver(
              *control, std::get<RichardsonData>(*report.additional_data));
            if (richardson_options.block_ssor)
              solver.solve(matrix, candidate, rhs, richardson_options.block_ssor->prepare(matrix));
            else
              solver.solve(matrix, candidate, rhs, dealii::PreconditionIdentity());
          }
        else
          {
#ifdef DEAL_II_WITH_UMFPACK
            dealii::SparseDirectUMFPACK inverse;
            report.termination = LinearTermination::factorization_failed;
            inverse.initialize(matrix, std::get<UMFPACKData>(*report.additional_data));
            report.termination = LinearTermination::solve_failed;
            candidate = rhs;
            inverse.solve(candidate);
            report.iterations = 1;
#else
            report.termination = LinearTermination::backend_unavailable;
            throw LinearSolveError(
              "This deal.II build has no UMFPACK support. Select solver=\"gmres\" "
              "explicitly, or rebuild deal.II with DEAL_II_WITH_UMFPACK=ON. "
              "No automatic fallback is performed.", report);
#endif
          }
      }
    catch (const dealii::SolverControl::NoConvergence &error)
      {
        record_monitor();
        record_residual();
        if ((cg || options.gmres || richardson) && !report.monitored_residual_norm)
          report.termination = LinearTermination::non_finite_result;
        else if ((cg || options.gmres || richardson) && report.iterations == cap)
          report.termination = LinearTermination::iteration_limit;
        throw LinearSolveError(error.what(), report);
      }
    catch (const detail::NonPositiveCurvature &error)
      {
        record_monitor();
        record_residual();
        report.termination = LinearTermination::incompatible_matrix;
        throw LinearSolveError(error.what(), report);
      }
    catch (const dealii::ExceptionBase &error)
      {
        record_monitor();
        throw LinearSolveError(error.what(), report);
      }

    record_monitor();
    record_residual();
    if (!report.residual_norm)
      {
        report.termination = LinearTermination::non_finite_result;
        throw LinearSolveError("The linear solve produced a non-finite algebraic residual", report);
      }

    if (policy.accept_max_iterations && !report.monitored_residual_norm)
      {
        report.termination = LinearTermination::non_finite_result;
        throw LinearSolveError("The iteration control did not report a finite residual", report);
      }
    const bool accepted_cap = policy.accept_max_iterations && report.iterations >= cap &&
      (unpreconditioned_target ? *report.residual_norm : *report.monitored_residual_norm) >
        *report.residual_tolerance;
    if (control && unpreconditioned_target && !accepted_cap &&
        *report.residual_norm > *report.residual_tolerance)
      {
        if (cg || options.gmres || richardson)
          report.termination = LinearTermination::residual_tolerance_not_met;
        throw LinearSolveError("The solver did not meet the assembled-system residual tolerance",
                               report);
      }

    const bool reconstruct = constraints.n_constraints() != 0;
    if (reconstruct)
      try
        {
          constraints.distribute(candidate);
        }
      catch (const dealii::ExceptionBase &error)
        {
          throw LinearSolveError(error.what(), report);
        }
    for (const double value : candidate)
      if (!std::isfinite(value))
        {
          report.termination = LinearTermination::non_finite_result;
          throw LinearSolveError("The reconstructed solution contains a non-finite value", report);
        }

    double free_norm = *report.residual_norm;
    if (reconstruct)
      {
        // After distribution only the free rows express the physical equations.
        matrix.vmult(residual, candidate);
        residual.sadd(-1., 1., rhs);
        constraints.set_zero(residual);
        free_norm = residual.l2_norm();
      }
    if (!std::isfinite(free_norm))
      {
        report.termination = LinearTermination::non_finite_result;
        throw LinearSolveError("The reconstructed solution has a non-finite free residual", report);
      }
    report.free_residual_norm = free_norm;
    if ((cg || options.gmres || richardson) && unpreconditioned_target && !accepted_cap &&
        free_norm > *report.residual_tolerance)
      {
        report.termination = LinearTermination::residual_tolerance_not_met;
        throw LinearSolveError(cg ? "CG did not meet the reconstructed free residual tolerance" :
                               gmres ? "GMRES did not meet the reconstructed free residual tolerance" :
                                       "Richardson did not meet the reconstructed free residual tolerance",
                               report);
      }

    solution.swap(candidate);
    report.termination = accepted_cap ? LinearTermination::accepted_iteration_limit :
                                       LinearTermination::solved;
    return report;
  }

  inline LinearSolveReport
  solve_serial(const dealii::SparseMatrix<double>      &matrix,
               const dealii::Vector<double>            &rhs,
               const dealii::AffineConstraints<double> &constraints,
               const std::string_view                   backend,
               dealii::Vector<double>                  &solution)
  {
    return solve_serial(matrix, rhs, constraints, SerialSolveOptions{backend}, solution);
  }
} // namespace py_dealii::linear

#endif
