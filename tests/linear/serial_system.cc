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
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/numerics/matrix_tools.h>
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
  compare_richardson_with_native()
  {
    DynamicSparsityPattern dynamic_pattern(4);
    for (unsigned int i = 0; i < 4; ++i)
      for (unsigned int j = 0; j < 4; ++j)
        dynamic_pattern.add(i, j);
    SparsityPattern pattern;
    pattern.copy_from(dynamic_pattern);
    auto matrix = std::make_shared<SparseMatrix<double>>(pattern);
    const double values[4][4] = {{8, 1, 0, 1}, {-2, 5, 1, 0}, {1, 0, 6, -1}, {0, 2, 1, 7}};
    for (unsigned int i = 0; i < 4; ++i)
      for (unsigned int j = 0; j < 4; ++j)
        matrix->set(i, j, values[i][j]);
    Vector<double> rhs(4);
    for (unsigned int i = 0; i < 4; ++i)
      rhs[i] = i + 1.;
    AffineConstraints<double> constraints;
    constraints.close();

    const auto compare = [&](const auto &preconditioner, const RichardsonData &data,
                             const RichardsonOptions &settings) {
      Vector<double> expected(4), actual(4);
      SolverControl control(settings.max_iterations, settings.atol, false, false);
      SolverRichardson<Vector<double>> native(control, data);
      native.solve(*matrix, expected, rhs, preconditioner);
      SerialSolveOptions options{"richardson"};
      options.richardson = settings;
      options.additional_data = data;
      const auto report = solve_serial(*matrix, rhs, constraints, options, actual);
      const auto &used = std::get<RichardsonData>(*report.additional_data);
      require(report.termination == LinearTermination::solved &&
                report.iterations == control.last_step() &&
                std::abs(*report.monitored_residual_norm - control.last_value()) < 2e-14 &&
                used.omega == data.omega &&
                used.use_preconditioned_residual == data.use_preconditioned_residual,
              "Richardson must reproduce native iterations, residual criterion and settings");
      actual -= expected;
      require(actual.linfty_norm() < 2e-14, "Richardson must reproduce the native solution");
    };
    compare(PreconditionIdentity(), RichardsonData(0.1, false), RichardsonOptions{});
    const BlockSSORData block_data(2, 0.8);
    NativeBlockSSOR native_preconditioner;
    native_preconditioner.initialize(*matrix, block_data);
    RichardsonOptions settings{"block_ssor"};
    settings.block_ssor = std::make_shared<BlockSSORSetup>(matrix, [] {}, block_data);
    compare(native_preconditioner, RichardsonData(0.85, false), settings);
    compare(native_preconditioner, RichardsonData(0.85, true), settings);
  }

  void
  check_gmres_additional_data()
  {
    DynamicSparsityPattern dynamic_pattern(4);
    for (unsigned int i = 0; i < 4; ++i)
      for (unsigned int j = 0; j < 4; ++j)
        dynamic_pattern.add(i, j);
    SparsityPattern pattern;
    pattern.copy_from(dynamic_pattern);
    SparseMatrix<double> matrix(pattern);
    const double values[4][4] = {{8, 1, 0, 1}, {-2, 5, 1, 0}, {1, 0, 6, -1}, {0, 2, 1, 7}};
    for (unsigned int i = 0; i < 4; ++i)
      for (unsigned int j = 0; j < 4; ++j)
        matrix.set(i, j, values[i][j]);
    Vector<double> rhs(4), actual(4), expected(4);
    rhs[0] = 29;
    rhs[1] = -3;
    rhs[2] = -13;
    rhs[3] = 28;
    AffineConstraints<double> constraints;
    constraints.close();

    const auto strategy = LinearAlgebra::OrthogonalizationStrategy::modified_gram_schmidt;
    GMRESData data(2, true, true, true, true, strategy);
    SolverControl control(100, 1e-12, false, false);
    SolverGMRES<Vector<double>> native(control, data);
    native.solve(matrix, expected, rhs, PreconditionIdentity());

    const SerialSolveOptions options{"gmres", std::nullopt,
                                     GMRESOptions{"identity", std::nullopt, 0.0, 1e-12, 100},
                                     SolverData(data)};
    const auto report = solve_serial(matrix, rhs, constraints, options, actual);
    const auto &used = std::get<GMRESData>(*report.additional_data);
    require(report.termination == LinearTermination::solved &&
              report.iterations == control.last_step() && report.iterations > 4 &&
              used.max_basis_size == 2 && used.right_preconditioning &&
              used.force_re_orthogonalization && used.batched_mode &&
              used.orthogonalization_strategy == strategy,
            "Restarted GMRES must honor all native settings and reproduce native iterations");
    actual -= expected;
    require(actual.linfty_norm() < 1e-14,
            "Restarted GMRES must reproduce the native solution");
  }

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

        const double target = 1e-12 * rhs.l2_norm();
        SolverControl control(20, target, false, false);
        SolverGMRES<Vector<double>>::AdditionalData data;
        data.use_default_residual = false;
        SolverGMRES<Vector<double>> solver(control, data);
        PreconditionJacobi<SparseMatrix<double>> jacobi;
        jacobi.initialize(matrix, 1.0);
        Vector<double> native(2);
        solver.solve(matrix, native, rhs, jacobi);

        const SerialSolveOptions options{"gmres", std::nullopt, GMRESOptions{"jacobi", 1.0, 0.0, target, 20}};
        const auto configured = solve_serial(matrix, rhs, constraints, options, solution);
        const double true_residual = matrix.residual(residual, solution, rhs);
        require(configured.termination == LinearTermination::solved &&
                  configured.iterations == control.last_step() &&
                  configured.residual_tolerance == target &&
                  configured.residual_norm == true_residual && true_residual <= target,
                "Configured GMRES must match deal.II Jacobi and the true residual target");
        native -= solution;
        require(native.linfty_norm() <= 1e-14 * scale,
                "Configured GMRES must match the independent deal.II Jacobi solution");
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
  compare_cg(const SparseMatrix<double> &matrix,
             const Vector<double> &rhs,
             const AffineConstraints<double> &constraints,
             const Vector<double> &direct,
             const Vector<double> *current = nullptr)
  {
    for (const auto method : {"identity", "ssor"})
      for (const double rtol : {1e-6, 1e-12})
        {
          const double target = rtol * rhs.l2_norm();
          SolverControl control(1000, target, false, false);
          SolverCG<Vector<double>> solver(control);
          Vector<double> native(rhs.size()), candidate, residual(rhs.size());
          if (current)
            for (types::global_dof_index i = 0; i < rhs.size(); ++i)
              native[i] = constraints.is_constrained(i) ? rhs[i] / matrix.el(i, i) : (*current)[i];
          const double initial_residual = matrix.residual(residual, native, rhs);
          if (std::string_view(method) == "ssor")
            {
              PreconditionSSOR<SparseMatrix<double>> ssor;
              ssor.initialize(matrix, 1.2);
              solver.solve(matrix, native, rhs, ssor);
            }
          else
            solver.solve(matrix, native, rhs, PreconditionIdentity());
          const double algebraic = matrix.residual(residual, native, rhs);
          constraints.distribute(native);

          const SerialSolveOptions options{"cg", CGOptions{method, std::nullopt, rtol}};
          const auto report = solve_serial(matrix, rhs, constraints, options, candidate, current);
          require(report.termination == LinearTermination::solved,
                  "Configured CG must converge");
          require(report.iterations == control.last_step() &&
                    report.residual_tolerance == target && report.monitored_residual_norm &&
                    std::abs(*report.monitored_residual_norm - control.last_value()) < 2e-13,
                  "CG must report the native SolverControl count, target and final monitor value");
          require(report.initial_algebraic_residual_norm &&
                    std::abs(*report.initial_algebraic_residual_norm - initial_residual) < 2e-13,
                  "CG must report the initial residual of the native algebraic iterate");
          require(report.residual_norm && std::abs(*report.residual_norm - algebraic) < 2e-13 &&
                    *report.residual_norm <= target,
                  "CG must report the recomputed residual before constraint distribution");

          matrix.residual(residual, candidate, rhs);
          constraints.set_zero(residual);
          require(report.free_residual_norm &&
                    std::abs(*report.free_residual_norm - residual.l2_norm()) < 2e-13 &&
                    *report.free_residual_norm <= target,
                  "CG must report the residual restricted to reconstructed free rows");
          candidate -= native;
          require(candidate.linfty_norm() < 2e-12,
                  "The CG solution must agree with the direct native solver call");
          native -= direct;
          const double solution_tolerance = rtol == 1e-6 ? 1e-4 : 2e-10;
          require(native.linfty_norm() < solution_tolerance,
                  "CG must agree with the accurate reference field");
          std::cout << method << (current ? " current" : " zero")
                    << " rtol=" << rtol << " steps=" << report.iterations
                    << " initial=" << *report.initial_algebraic_residual_norm
                    << " algebraic=" << *report.residual_norm
                    << " free=" << *report.free_residual_norm << '\n';
        }
  }

  void
  check_small_spd()
  {
    DynamicSparsityPattern dynamic_pattern(2);
    for (unsigned int i = 0; i < 2; ++i)
      for (unsigned int j = 0; j < 2; ++j)
        dynamic_pattern.add(i, j);
    SparsityPattern pattern;
    pattern.copy_from(dynamic_pattern);
    SparseMatrix<double> matrix(pattern);
    matrix.set(0, 0, 4);
    matrix.set(0, 1, 1);
    matrix.set(1, 0, 1);
    matrix.set(1, 1, 3);
    AffineConstraints<double> constraints;
    constraints.close();
    Vector<double> exact(2), rhs(2), current(2);
    exact[0] = 2;
    exact[1] = -1;
    matrix.vmult(rhs, exact);
    current[0] = 1;
    current[1] = 1;
    compare_cg(matrix, rhs, constraints, exact, &current);

    const SerialSolveOptions options{"cg", CGOptions{"identity", std::nullopt, 0.}};
    Vector<double> solution;
    const auto report = solve_serial(matrix, rhs, constraints, options, solution, &exact);
    require(report.iterations == 0 && report.initial_algebraic_residual_norm == 0. &&
              solution == exact,
            "An exact current field must converge without a CG step");
  }

  void
  check_poisson(const unsigned int degree, const bool adaptive)
  {
    Triangulation<2> mesh;
    GridGenerator::subdivided_hyper_cube(mesh, 2);
    if (adaptive)
      {
        mesh.begin_active()->set_refine_flag();
        mesh.execute_coarsening_and_refinement();
      }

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
    require((hanging > 0) == adaptive && constraints.n_constraints() < dofs.n_dofs(),
            "The mesh must have free DoFs and hanging nodes only after local refinement");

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
                  message.find("solver=\"gmres\"") != std::string::npos &&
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

    std::cout << "Q" << degree << (adaptive ? " adaptive" : " uniform") << '\n';
    compare_cg(matrix, rhs, constraints, solution);
    if (degree == 2 && adaptive)
      {
        Vector<double> current(solution);
        for (const auto &[index, point] : points)
          current[index] += point[0] * (1 - point[0]) * point[1] * (1 - point[1]);
        constraints.distribute(current);
        compare_cg(matrix, rhs, constraints, solution, &current);
      }
  }

  template <int dim>
  class TutorialBoundary : public Function<dim>
  {
  public:
    double
    value(const Point<dim> &point, const unsigned int = 0) const override
    {
      return dim == 2 ? 0. : point.square();
    }
  };

  template <int dim>
  void
  check_tutorial_identity()
  {
    Triangulation<dim> mesh;
    GridGenerator::hyper_cube(mesh, -1, 1);
    mesh.refine_global(dim == 2 ? 5 : 4);
    FE_Q<dim> element(1);
    DoFHandler<dim> dofs(mesh);
    dofs.distribute_dofs(element);
    const QGauss<dim> quadrature(2);
    FEValues<dim> values(element, quadrature,
                         update_values | update_gradients | update_quadrature_points | update_JxW_values);
    DynamicSparsityPattern dynamic_pattern(dofs.n_dofs());
    DoFTools::make_sparsity_pattern(dofs, dynamic_pattern);
    SparsityPattern pattern;
    pattern.copy_from(dynamic_pattern);
    SparseMatrix<double> matrix(pattern);
    Vector<double> rhs(dofs.n_dofs()), seed(dofs.n_dofs());
    const unsigned int n = element.n_dofs_per_cell();
    FullMatrix<double> local_matrix(n, n);
    Vector<double> local_rhs(n);
    std::vector<types::global_dof_index> indices(n);
    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        local_matrix = 0;
        local_rhs = 0;
        for (const auto q : values.quadrature_point_indices())
          {
            double forcing = 1.;
            if constexpr (dim == 3)
              {
                forcing = 0.;
                for (unsigned int axis = 0; axis < dim; ++axis)
                  forcing += 4 * std::pow(values.quadrature_point(q)[axis], 4);
              }
            for (const auto i : values.dof_indices())
              {
                local_rhs[i] += forcing * values.shape_value(i, q) * values.JxW(q);
                for (const auto j : values.dof_indices())
                  local_matrix(i, j) += (values.shape_grad(i, q) * values.shape_grad(j, q)) *
                                        values.JxW(q);
              }
          }
        cell->get_dof_indices(indices);
        matrix.add(indices, local_matrix);
        rhs.add(indices, local_rhs);
      }
    std::map<types::global_dof_index, double> prescribed;
    VectorTools::interpolate_boundary_values(dofs, 0, TutorialBoundary<dim>(), prescribed);
    MatrixTools::apply_boundary_values(prescribed, matrix, seed, rhs);
    AffineConstraints<double> constraints;
    for (const auto &[index, value] : prescribed)
      {
        constraints.add_line(index);
        constraints.set_inhomogeneity(index, value);
      }
    constraints.close();

    // Step-3 has homogeneous data. Use the same zero initial guess for both
    // calls in the lifted step-4 variant.
    Vector<double> direct(seed);
#ifdef DEAL_II_WITH_UMFPACK
    SparseDirectUMFPACK inverse;
    inverse.initialize(matrix);
    inverse.vmult(direct, rhs);
#else
    SolverControl control(1000, 1e-12 * rhs.l2_norm(), false, false);
    SolverCG<Vector<double>> solver(control);
    solver.solve(matrix, direct, rhs, PreconditionIdentity());
#endif
    std::cout << (dim == 2 ? "step-3" : "step-4") << " DoFs=" << dofs.n_dofs() << '\n';
    compare_cg(matrix, rhs, constraints, direct);
  }
} // namespace

int
main()
{
  try
    {
      check_gmres_tolerance();
      check_gmres_additional_data();
      compare_richardson_with_native();
      check_small_spd();
      for (const auto degree : {1, 2})
        for (const bool adaptive : {false, true})
          check_poisson(degree, adaptive);
      check_tutorial_identity<2>();
      check_tutorial_identity<3>();
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
