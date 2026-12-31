// Independent FEValues reference for the Step-8 teaching script.
#include <deal.II/base/function_lib.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/vector_tools.h>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

namespace
{
  using namespace dealii;
  constexpr unsigned int dim = 2;

  Tensor<1, dim>
  body_force(const Point<dim> &point)
  {
    constexpr double radius_squared = 0.2 * 0.2;
    Tensor<1, dim>    force;
    force[0] = (point.distance_square(Point<dim>(-0.5, 0.0)) < radius_squared ||
                point.distance_square(Point<dim>(0.5, 0.0)) < radius_squared);
    force[1] = point.norm_square() < radius_squared;
    return force;
  }

  void
  replay_marking(Triangulation<dim> &mesh, const std::filesystem::path &path)
  {
    std::ifstream input(path);
    if (!input)
      throw std::runtime_error("Cannot open marking record: " + path.string());

    std::map<std::string, char> flags;
    std::string                id;
    char                       flag;
    while (input >> id >> flag)
      if ((flag != 'r' && flag != 'c') || !flags.emplace(id, flag).second)
        throw std::runtime_error("Invalid marking record for " + id);

    for (const auto &cell : mesh.active_cell_iterators())
      {
        cell->clear_refine_flag();
        cell->clear_coarsen_flag();
        const auto mark = flags.find(cell->id().to_string());
        if (mark == flags.end())
          continue;
        if (mark->second == 'r')
          cell->set_refine_flag();
        else
          cell->set_coarsen_flag();
        flags.erase(mark);
      }
    if (!flags.empty())
      throw std::runtime_error("Marking record contains inactive cells");
    mesh.execute_coarsening_and_refinement();
  }

  void
  reference_cycle(Triangulation<dim> &mesh,
                  const unsigned int cycle,
                  const std::filesystem::path &marking_dir)
  {
    const FESystem<dim> element(FE_Q<dim>(1), dim);
    const QGauss<dim>   quadrature(2);
    DoFHandler<dim>     dofs(mesh);
    dofs.distribute_dofs(element);

    AffineConstraints<double> constraints;
    DoFTools::make_hanging_node_constraints(dofs, constraints);
    VectorTools::interpolate_boundary_values(
      dofs, 0, Functions::ZeroFunction<dim>(dim), constraints);
    constraints.close();

    DynamicSparsityPattern pattern(dofs.n_dofs());
    DoFTools::make_sparsity_pattern(dofs, pattern, constraints, false);
    SparsityPattern sparsity;
    sparsity.copy_from(pattern);
    SparseMatrix<double> matrix(sparsity);
    Vector<double>       rhs(dofs.n_dofs()), solution(dofs.n_dofs());

    FEValues<dim> values(element,
                         quadrature,
                         update_values | update_gradients | update_quadrature_points |
                           update_JxW_values);
    const FEValuesExtractors::Vector displacement(0);
    const unsigned int local_dofs = element.n_dofs_per_cell();
    FullMatrix<double> local_matrix(local_dofs, local_dofs);
    Vector<double>     local_rhs(local_dofs);
    std::vector<types::global_dof_index> indices(local_dofs);
    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        local_matrix = 0;
        local_rhs    = 0;
        for (const auto q : values.quadrature_point_indices())
          {
            const auto force = body_force(values.quadrature_point(q));
            for (const auto i : values.dof_indices())
              {
                const auto eps_i = values[displacement].symmetric_gradient(i, q);
                const auto div_i = values[displacement].divergence(i, q);
                local_rhs(i) += values[displacement].value(i, q) * force * values.JxW(q);
                for (const auto j : values.dof_indices())
                  local_matrix(i, j) +=
                    (2.0 * (eps_i * values[displacement].symmetric_gradient(j, q)) +
                     div_i * values[displacement].divergence(j, q)) * values.JxW(q);
              }
          }
        cell->get_dof_indices(indices);
        constraints.distribute_local_to_global(local_matrix, local_rhs, indices, matrix, rhs);
      }

    SolverControl control(1000, 1.e-6 * rhs.l2_norm());
    SolverCG<Vector<double>> solver(control);
    PreconditionSSOR<SparseMatrix<double>> preconditioner;
    preconditioner.initialize(matrix, 1.2);
    solver.solve(matrix, solution, rhs, preconditioner);
    constraints.distribute(solution);

    double energy = 0;
    std::vector<SymmetricTensor<2, dim>> strains(quadrature.size());
    std::vector<double>                  divergences(quadrature.size());
    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        values[displacement].get_function_symmetric_gradients(solution, strains);
        values[displacement].get_function_divergences(solution, divergences);
        for (const auto q : values.quadrature_point_indices())
          energy += (2.0 * (strains[q] * strains[q]) + divergences[q] * divergences[q]) *
                    values.JxW(q);
      }

    Vector<float> indicators(mesh.n_active_cells());
    KellyErrorEstimator<dim>::estimate(dofs, QGauss<dim - 1>(2), {}, solution, indicators);
    if (cycle < 7)
      GridRefinement::refine_and_coarsen_fixed_number(mesh, indicators, 0.30, 0.03);

    std::cout << cycle << ' ' << mesh.n_active_cells() << ' ' << dofs.n_dofs() << ' '
              << energy << ' ' << control.last_step() << '\n';
    for (const auto value : solution)
      std::cout << value << ' ';
    std::cout << '\n';
    for (const auto &cell : dofs.active_cell_iterators())
      {
        cell->get_dof_indices(indices);
        std::cout << cell->id().to_string() << ' ' << indicators[cell->active_cell_index()] << ' '
                  << static_cast<bool>(cell->refine_flag_set()) << ' '
                  << cell->coarsen_flag_set();
        for (const auto index : indices)
          std::cout << ' ' << index;
        std::cout << '\n';
      }
    dofs.clear();
    if (cycle < 7)
      replay_marking(mesh, marking_dir / (std::to_string(cycle) + ".txt"));
  }
}

int
main(int argc, char **argv)
{
  if (argc != 2)
    {
      std::cerr << "usage: step8_reference MARKING_DIRECTORY\n";
      return 2;
    }
  dealii::Triangulation<dim> mesh;
  dealii::GridGenerator::hyper_cube(mesh, -1.0, 1.0);
  mesh.refine_global(4);
  std::cout << std::setprecision(17);
  for (unsigned int cycle = 0; cycle < 8; ++cycle)
    reference_cycle(mesh, cycle, argv[1]);
}
