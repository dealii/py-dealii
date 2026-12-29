// Exercise the unavailable-backend branch without changing the deal.II install.
#include <deal.II/base/config.h>
#ifdef PY_DEALII_TEST_WITHOUT_UMFPACK
#  undef DEAL_II_WITH_UMFPACK
#endif

#include "assembly/scalar_system.h"
#include "linear/serial_system.h"

#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/numerics/vector_tools_boundary.h>

#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>

namespace
{
  using namespace dealii;
  using namespace py_dealii::assembly;
  using namespace py_dealii::linear;

  void
  require(const bool condition, const char *description)
  {
    if (!condition)
      throw std::runtime_error(description);
  }

  class AffineSolution : public Function<2>
  {
  public:
    double
    value(const Point<2> &point, const unsigned int = 0) const override
    {
      return 1 + point[0] + 2 * point[1];
    }
  };

  void
  check_gmres_tolerance()
  {
    DynamicSparsityPattern dynamic_pattern(2);
    for (unsigned int i = 0; i < 2; ++i)
      for (unsigned int j = 0; j < 2; ++j)
        dynamic_pattern.add(i, j);
    SparsityPattern pattern;
    pattern.copy_from(dynamic_pattern);
    SparseMatrix<double> matrix(pattern);
    // A nonsymmetric fixture guards against accidentally selecting CG.
    matrix.set(0, 0, 4);
    matrix.set(0, 1, 1);
    matrix.set(1, 0, -2);
    matrix.set(1, 1, 3);
    AffineConstraints<double> constraints;
    constraints.close();
    for (const double scale : {0.0, 1e-16, 1e-10, 1.0, 1e6})
      {
        Vector<double> rhs(2), solution(1);
        rhs[0] = 7 * scale;
        rhs[1] = -7 * scale;
        solution[0] = 99;
        const auto report = solve_serial(matrix, rhs, constraints, "gmres", solution);
        Vector<double> residual(2);
        const double norm = matrix.residual(residual, solution, rhs);
        require(report.termination == LinearTermination::solved &&
                  report.residual_norm && norm == *report.residual_norm &&
                  norm <= std::max(1e-14, 1e-12 * rhs.l2_norm()),
                "GMRES must report the true residual within its absolute/relative target");
        require(std::abs(solution[0] - 2 * scale) < 1e-12 * std::max(1.0, scale) &&
                  std::abs(solution[1] + scale) < 1e-12 * std::max(1.0, scale),
                "GMRES must solve a nonsymmetric system independently of the input vector");
      }
    std::cout << "GMRES nonsymmetric, zero RHS and scaled tolerance checks passed\n";

    // Force failure after a successful algebraic solve, during reconstruction.
    AffineConstraints<double> nonfinite_constraints;
    nonfinite_constraints.add_line(0);
    nonfinite_constraints.set_inhomogeneity(0, std::numeric_limits<double>::infinity());
    nonfinite_constraints.close();
    std::ostringstream before;
    nonfinite_constraints.print(before);
    for (const auto backend : {"gmres", "umfpack"})
      {
#ifndef DEAL_II_WITH_UMFPACK
        if (std::string_view(backend) == "umfpack")
          continue;
#endif
        Vector<double> rhs(2), solution(1);
        solution[0] = 99;
        bool rejected = false;
        try
          {
            solve_serial(matrix, rhs, nonfinite_constraints, backend, solution);
          }
        catch (const LinearSolveError &error)
          {
            rejected = error.report.termination == LinearTermination::non_finite_result &&
                       error.report.residual_norm && *error.report.residual_norm == 0;
          }
        require(rejected && solution.size() == 1 && solution[0] == 99,
                "A failed reconstruction must not publish a partial solution");
        std::ostringstream after;
        nonfinite_constraints.print(after);
        require(after.str() == before.str() && nonfinite_constraints.is_closed(),
                "A failed reconstruction must preserve the constraints");
      }
    std::cout << "Non-finite reconstruction preserves solution and constraints\n";
  }

  void
  check_poisson(const unsigned int degree)
  {
    Triangulation<2> mesh;
    GridGenerator::subdivided_hyper_cube(mesh, 2);
    mesh.begin_active()->set_refine_flag();
    mesh.execute_coarsening_and_refinement();

    const FE_Q<2>      element(degree);
    const MappingQ1<2> mapping;
    const QGauss<2>    quadrature(degree + 1);
    DoFHandler<2>      dofs(mesh);
    dofs.distribute_dofs(element);

    AffineConstraints<double> constraints;
    DoFTools::make_hanging_node_constraints(dofs, constraints);
    const auto hanging = constraints.n_constraints();
    const AffineSolution expected;
    VectorTools::interpolate_boundary_values(mapping, dofs, 0, expected,
                                             constraints);
    constraints.close();
    require(hanging > 0 && constraints.n_constraints() < dofs.n_dofs(),
            "The fixture must exercise hanging and free degrees of freedom");

    DynamicSparsityPattern dynamic_pattern(dofs.n_dofs());
    DoFTools::make_sparsity_pattern(dofs, dynamic_pattern, constraints, false);
    SparsityPattern pattern;
    pattern.copy_from(dynamic_pattern);
    SparseMatrix<double> matrix(pattern);
    Vector<double>       rhs;
    const std::vector<ScalarSlot> gradient{ScalarSlot::dx, ScalarSlot::dy};
    assemble_scalar_system(dofs, mapping, quadrature, constraints,
                           {2, gradient, gradient}, {1, {ScalarSlot::value}, {}},
                           update_default,
                           [](const auto &, const auto &) {},
                           [](const auto, double *out) {
                             out[0] = out[3] = 1;
                             out[1] = out[2] = 0;
                             return 0;
                           },
                           [](const auto, double *out) {
                             out[0] = 0;
                             return 0;
                           },
                           matrix, rhs);

    Vector<double> solution(1);
    solution[0] = 9;
    bool unknown_backend_rejected = false;
    try
      {
        solve_serial(matrix, rhs, constraints, "unknown", solution);
      }
    catch (const std::invalid_argument &)
      {
        unknown_backend_rejected = true;
      }
    require(unknown_backend_rejected && solution.size() == 1 && solution[0] == 9,
            "An unsupported backend must preserve the input solution");

    std::ostringstream original_constraints;
    constraints.print(original_constraints);
    const auto points = DoFTools::map_dofs_to_support_points(mapping, dofs);
    for (const auto backend : {"gmres", "umfpack"})
      {
#ifndef DEAL_II_WITH_UMFPACK
        if (std::string_view(backend) == "umfpack")
          {
            const Vector<double> accepted(solution);
            bool unavailable_backend_rejected = false;
            try
              {
                solve_serial(matrix, rhs, constraints, backend, solution);
              }
            catch (const LinearSolveError &error)
              {
                const std::string message(error.what());
                unavailable_backend_rejected =
                  error.report.termination == LinearTermination::backend_unavailable &&
                  !error.report.residual_norm &&
                  message.find("backend=\"gmres\"") != std::string::npos &&
                  message.find("DEAL_II_WITH_UMFPACK=ON") != std::string::npos;
              }
            require(unavailable_backend_rejected && solution == accepted,
                    "Missing UMFPACK must give guidance and preserve the solution");
            continue;
          }
#endif
        const auto report = solve_serial(matrix, rhs, constraints, backend, solution);
        require(report.termination == LinearTermination::solved &&
                  report.residual_norm &&
                  *report.residual_norm <= std::max(1e-14, 1e-12 * rhs.l2_norm()),
                "The assembled Poisson residual must meet the solver tolerance");
        require(solution.size() == dofs.n_dofs(), "Expected the reconstructed field");
        for (const auto &[index, point] : points)
          require(std::abs(solution[index] - expected.value(point)) < 1e-10,
                  "The reconstructed Poisson solution must equal the affine field");
        std::ostringstream after_success;
        constraints.print(after_success);
        require(after_success.str() == original_constraints.str() && constraints.is_closed(),
                "Solving must preserve closed constraints");

        SparseMatrix<double> singular(pattern);
        const Vector<double> accepted(solution);
        bool singular_system_rejected = false;
        try
          {
            solve_serial(singular, rhs, constraints, backend, solution);
          }
        catch (const LinearSolveError &error)
          {
            // GMRES may detect breakdown through NoConvergence or return a
            // non-finite candidate, depending on the deal.II implementation.
            const auto termination = error.report.termination;
            singular_system_rejected =
              (std::string_view(backend) == "umfpack" ?
                 termination == LinearTermination::factorization_failed :
                 (termination == LinearTermination::solve_failed ||
                  termination == LinearTermination::non_finite_result)) &&
              (!error.report.residual_norm ||
               (std::string_view(backend) == "gmres" &&
                std::isfinite(*error.report.residual_norm) &&
                *error.report.residual_norm > std::max(1e-14, 1e-12 * rhs.l2_norm())));
            std::cout << backend << " singular failure: "
                      << (termination == LinearTermination::non_finite_result ?
                            "non_finite_result" :
                            (termination == LinearTermination::factorization_failed ?
                               "factorization_failed" : "solve_failed")) << '\n';
          }
        require(singular_system_rejected, "Expected a report for a singular solve");
        require(solution == accepted,
                "A failed solve must preserve the previously accepted solution exactly");
        std::ostringstream after_failure;
        constraints.print(after_failure);
        require(after_failure.str() == original_constraints.str() && constraints.is_closed(),
                "A failed solve must preserve closed constraints");
        // Reuse the same assembled system and constraints after failure.
        solve_serial(matrix, rhs, constraints, backend, solution);
        std::cout << "Q" << degree << " " << backend
                  << ": affine patch, residual, singular failure and reuse passed\n";
      }
  }
} // namespace

int
main()
{
  try
    {
      check_gmres_tolerance();
      check_poisson(1);
      check_poisson(2);
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
