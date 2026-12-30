#include "refinement_plan.h"

#include <deal.II/base/config.h>
#include <deal.II/base/function_lib.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/vector_tools_boundary.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <utility>

namespace step6
{
  using namespace dealii;

  constexpr int dim = 2;
  constexpr unsigned int degree = 2;
  constexpr unsigned int gauss_points = 3;
  constexpr unsigned int max_iterations = 1000;
  constexpr double ssor = 1.2;
  constexpr double relative_tolerance = 1e-6;
  constexpr double tight_relative_tolerance = 1e-12;
  constexpr unsigned int small_system_limit = 256;
  constexpr double refine_fraction = 0.30;
  constexpr double coarsen_fraction = 0.03;

  template <typename Range, typename Write>
  void
  array(std::ostream &out, const Range &values, const Write &write)
  {
    out << '[';
    bool first = true;
    for (const auto &value : values)
      {
        if (!std::exchange(first, false))
          out << ',';
        write(value);
      }
    out << ']';
  }

  template <typename Range>
  void
  numbers(std::ostream &out, const Range &values)
  {
    array(out, values, [&out](const auto value) { out << value; });
  }

  void
  point(std::ostream &out, const Point<dim> &p)
  {
    out << '[' << p[0] << ',' << p[1] << ']';
  }

  double
  coefficient(const Point<dim> &p)
  {
    return p.square() < 0.25 ? 20.0 : 1.0;
  }

  struct LocalContribution
  {
    LocalContribution(const unsigned int n_dofs)
      : matrix(n_dofs, n_dofs)
      , rhs(n_dofs)
    {}

    std::string id;
    std::vector<Point<dim>> quadrature_points;
    std::vector<double> coefficients;
    FullMatrix<double> matrix;
    Vector<double> rhs;
  };

  struct Solve
  {
    Vector<double> solution;
    unsigned int iterations;
    double tolerance;
    double residual;
  };

  class System
  {
  public:
    System(const MappingQ1<dim> &mapping, const DoFHandler<dim> &dofs)
      : mapping(mapping)
      , dofs(dofs)
      , rhs(dofs.n_dofs())
    {
      DoFTools::make_hanging_node_constraints(dofs, constraints);
      VectorTools::interpolate_boundary_values(mapping,
                                               dofs,
                                               0,
                                               Functions::ZeroFunction<dim>(),
                                               constraints);
      constraints.close();

      DynamicSparsityPattern pattern(dofs.n_dofs());
      DoFTools::make_sparsity_pattern(dofs, pattern, constraints, false);
      sparsity.copy_from(pattern);
      matrix.reinit(sparsity);
    }

    void
    assemble(const bool add_advection = false)
    {
      const QGauss<dim> quadrature(gauss_points);
      FEValues<dim> values(mapping,
                           dofs.get_fe(),
                           quadrature,
                           update_values | update_gradients | update_quadrature_points |
                             update_JxW_values);
      LocalContribution local(dofs.get_fe().n_dofs_per_cell());
      std::vector<types::global_dof_index> indices(local.rhs.size());
      local.coefficients.resize(quadrature.size());
      for (const auto &cell : dofs.active_cell_iterators())
        {
          values.reinit(cell);
          local.id = cell->id().to_string();
          local.matrix = 0;
          local.rhs = 0;
          local.quadrature_points = values.get_quadrature_points();
          for (const auto q : values.quadrature_point_indices())
            {
              const double k = coefficient(local.quadrature_points[q]);
              local.coefficients[q] = k;
              for (const auto i : values.dof_indices())
                {
                  const double test_value = values.shape_value(i, q);
                  local.rhs(i) += test_value * values.JxW(q);
                  for (const auto j : values.dof_indices())
                    {
                      double integrand = k * (values.shape_grad(i, q) * values.shape_grad(j, q));
                      if (add_advection)
                        integrand += test_value * values.shape_grad(j, q)[0];
                      local.matrix(i, j) += integrand * values.JxW(q);
                    }
                }
            }
          cell->get_dof_indices(indices);
          constraints.distribute_local_to_global(local.matrix, local.rhs, indices, matrix, rhs);
          if (samples.empty())
            samples.push_back(local);
          const auto [low, high] = std::minmax_element(local.coefficients.begin(),
                                                      local.coefficients.end());
          if (!has_interface_sample && *low != *high)
            {
              has_interface_sample = true;
              if (samples.front().id != local.id)
                samples.push_back(local);
            }
        }
    }

    Solve
    solve(const double relative) const
    {
      const double tolerance = relative * rhs.l2_norm();
      Solve result{Vector<double>(dofs.n_dofs()), 0, tolerance, 0.0};
      SolverControl control(max_iterations, tolerance);
      SolverCG<Vector<double>> cg(control);
      PreconditionSSOR<SparseMatrix<double>> preconditioner;
      preconditioner.initialize(matrix, ssor);
      cg.solve(matrix, result.solution, rhs, preconditioner);
      result.iterations = control.last_step();
      Vector<double> residual(rhs.size());
      result.residual = matrix.residual(residual, result.solution, rhs);
      constraints.distribute(result.solution);
      return result;
    }

    void
    write(std::ostream &out, const bool full_system) const
    {
      std::vector<types::global_dof_index> free_dofs;
      double frobenius_squared = 0.0;
      unsigned int n_entries = 0;
      for (types::global_dof_index row = 0; row != dofs.n_dofs(); ++row)
        if (!constraints.is_constrained(row))
          {
            free_dofs.push_back(row);
            for (auto entry = matrix.begin(row); entry != matrix.end(row); ++entry)
              {
                const double value = entry->value();
                frobenius_squared += value * value;
                n_entries += (value != 0.0);
              }
          }

      out << "{\"free_dofs\":";
      numbers(out, free_dofs);
      out << ",\"constraints\":";
      array(out, constraints.get_lines(), [&out](const auto &line) {
        out << '[' << line.index << ',' << line.inhomogeneity << ',';
        array(out, line.entries, [&out](const auto &entry) {
          out << '[' << entry.first << ',' << entry.second << ']';
        });
        out << ']';
      });
      out << ",\"rhs_l2\":" << rhs.l2_norm() << ",\"matrix_frobenius\":"
          << std::sqrt(frobenius_squared) << ",\"nnz\":" << n_entries;
      if (full_system || dofs.n_dofs() <= small_system_limit)
        {
          out << ",\"rhs\":";
          array(out, free_dofs, [&](const auto i) { out << rhs(i); });
          out << ",\"entries\":[";
          bool first = true;
          for (const auto row : free_dofs)
            for (auto entry = matrix.begin(row); entry != matrix.end(row); ++entry)
              if (entry->value() != 0.0)
                {
                  if (!std::exchange(first, false))
                    out << ',';
                  out << '[' << row << ',' << entry->column() << ',' << entry->value() << ']';
                }
          out << ']';
        }
      out << ",\"samples\":";
      array(out, samples, [&out](const LocalContribution &sample) {
        out << "{\"id\":" << std::quoted(sample.id) << ",\"points\":";
        array(out, sample.quadrature_points, [&out](const auto &p) { point(out, p); });
        out << ",\"coefficients\":";
        numbers(out, sample.coefficients);
        out << ",\"rhs\":";
        numbers(out, sample.rhs);
        out << ",\"matrix\":[";
        for (unsigned int i = 0; i != sample.matrix.m(); ++i)
          {
            if (i != 0)
              out << ',';
            out << '[';
            for (unsigned int j = 0; j != sample.matrix.n(); ++j)
              {
                if (j != 0)
                  out << ',';
                out << sample.matrix(i, j);
              }
            out << ']';
          }
        out << "]}";
      });
      out << '}';
    }

    bool has_interface_sample = false;

  private:
    const MappingQ1<dim> &mapping;
    const DoFHandler<dim> &dofs;
    AffineConstraints<double> constraints;
    SparsityPattern sparsity;
    SparseMatrix<double> matrix;
    Vector<double> rhs;
    std::vector<LocalContribution> samples;
  };

  void
  write_solve(std::ostream &out, const Solve &solve, const bool full_system)
  {
    out << "{\"iterations\":" << solve.iterations << ",\"tolerance\":" << solve.tolerance
        << ",\"residual_l2\":" << solve.residual << ",\"solution_l2\":" << solve.solution.l2_norm();
    if (full_system || solve.solution.size() <= small_system_limit)
      {
        out << ",\"solution\":";
        numbers(out, solve.solution);
      }
    out << '}';
  }

  struct Options
  {
    bool compact = false;
    bool square = false;
    bool full_system = false;
    std::string write_plan;
    std::string replay;
  };

  Options
  parse_options(const int argc, char **argv)
  {
    Options options;
    for (int i = 1; i < argc; ++i)
      {
        const std::string argument = argv[i];
        if (argument == "--compact")
          options.compact = true;
        else if (argument == "--nonconforming-square")
          options.square = true;
        else if (argument == "--full-system")
          options.full_system = true;
        else if (argument == "--write-plan" && i + 1 < argc)
          options.write_plan = argv[++i];
        else if (argument == "--replay" && i + 1 < argc)
          options.replay = argv[++i];
        else
          throw std::runtime_error("unknown argument or missing filename: " + argument);
      }
    if ((options.compact && !options.replay.empty()) ||
        (options.square && (options.compact || !options.replay.empty() || !options.write_plan.empty())))
      throw std::runtime_error("--replay determines the cycle count; the square always uses one cycle");
    return options;
  }

  void
  run(const Options &options, std::ostream &out)
  {
    const auto replay_plan = options.replay.empty() ? std::vector<Marks>{} : read_plan(options.replay);
    const unsigned int n_cycles = !options.replay.empty() ? replay_plan.size() + 1 :
                                  options.square ? 1 : options.compact ? 2 : 8;
    std::vector<Marks> plan;
    Triangulation<dim> mesh;
    if (options.square)
      {
        GridGenerator::subdivided_hyper_cube(mesh, 2);
        mesh.begin_active()->set_refine_flag();
        mesh.execute_coarsening_and_refinement();
      }
    else
      {
        GridGenerator::hyper_ball(mesh);
        mesh.refine_global(1);
      }

    const MappingQ1<dim> mapping;
    const FE_Q<dim> fe(degree);
    DoFHandler<dim> dofs(mesh);
    out << "{\"schema_version\":1,\"dealii_version\":" << std::quoted(DEAL_II_PACKAGE_VERSION)
        << ",\"case\":" << std::quoted(options.square ? "nonconforming-square" : "disk")
        << ",\"settings\":{\"degree\":" << degree << ",\"gauss_points\":" << gauss_points
        << ",\"max_iterations\":" << max_iterations << ",\"ssor\":" << ssor
        << ",\"relative_tolerance\":" << relative_tolerance
        << ",\"tight_relative_tolerance\":" << tight_relative_tolerance
        << ",\"refine_fraction\":" << refine_fraction << ",\"coarsen_fraction\":" << coarsen_fraction
        << "},\"cycles\":[\n";
    for (unsigned int cycle = 0; cycle != n_cycles; ++cycle)
      {
        if (cycle != 0)
          out << ",\n";
        dofs.distribute_dofs(fe);
        Vector<float> kelly(mesh.n_active_cells());
        {
          System system(mapping, dofs);
          system.assemble();
          if (cycle == 0 && !system.has_interface_sample)
            throw std::runtime_error("expected an initial cell sampling both coefficients");
          const Solve solve = system.solve(relative_tolerance);
          KellyErrorEstimator<dim>::estimate(mapping, dofs, QGauss<dim - 1>(gauss_points),
                                             {}, solve.solution, kelly);
          out << "{\"cycle\":" << cycle << ",\"n_dofs\":" << dofs.n_dofs()
              << ",\"support_points\":";
          std::vector<Point<dim>> points;
          DoFTools::map_dofs_to_support_points(mapping, dofs, points);
          array(out, points, [&out](const auto &p) { point(out, p); });
          out << ",\"cells\":";
          std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
          array(out, dofs.active_cell_iterators(), [&](const auto &cell) {
            out << "{\"id\":" << std::quoted(cell->id().to_string())
                << ",\"level\":" << cell->level() << ",\"dofs\":";
            cell->get_dof_indices(indices);
            numbers(out, indices);
            out << ",\"vertices\":";
            array(out, cell->vertex_indices(), [&](const auto v) { point(out, cell->vertex(v)); });
            out << ",\"kelly\":" << kelly(cell->active_cell_index()) << '}';
          });
          out << ",\"system\":";
          system.write(out, options.full_system);
          out << ",\"solve\":";
          write_solve(out, solve, options.full_system);
          if (dofs.n_dofs() <= small_system_limit)
            {
              out << ",\"tight_solve\":";
              write_solve(out, system.solve(tight_relative_tolerance), options.full_system);
            }
          if (options.square)
            {
              System asymmetric(mapping, dofs);
              asymmetric.assemble(true);
              out << ",\"asymmetric_system\":";
              asymmetric.write(out, options.full_system);
            }
        }
        out << ",\"adaptation\":";
        if (cycle + 1 == n_cycles)
          out << "null";
        else
          {
            if (options.replay.empty())
              GridRefinement::refine_and_coarsen_fixed_number(mesh, kelly, refine_fraction,
                                                              coarsen_fraction);
            else
              apply_marks(mesh, replay_plan[cycle]);
            plan.push_back(collect_marks(mesh));
            out << "{\"marks\":";
            array(out, plan.back().actions, [&out](const auto &entry) {
              out << '[' << std::quoted(entry.first) << ",\"" << static_cast<char>(entry.second) << "\"]";
            });
            mesh.execute_coarsening_and_refinement();
            out << ",\"active_after\":";
            array(out, mesh.active_cell_iterators(), [&out](const auto &cell) {
              out << '[' << std::quoted(cell->id().to_string()) << ',' << cell->level() << ']';
            });
            out << '}';
          }
        out << '}';
      }
    out << "\n]}\n";
    if (!options.write_plan.empty())
      write_plan(options.write_plan, plan);
  }
}

int
main(const int argc, char **argv)
{
  try
    {
      dealii::MultithreadInfo::set_thread_limit(1);
      std::cout.imbue(std::locale::classic());
      std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
      step6::run(step6::parse_options(argc, argv), std::cout);
      return 0;
    }
  catch (const std::exception &error)
    {
      std::cerr << "step6_reference: " << error.what() << '\n';
      return 1;
    }
}
