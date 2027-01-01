#include <deal.II/base/function.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <set>
#include <string>

using namespace dealii;

namespace
{
  class Exact : public Function<2>
  {
  public:
    double value(const Point<2> &p, const unsigned int = 0) const override
    {
      return std::exp(p[0] + std::sin(10 * p[1] + 5 * p[0] * p[0]));
    }

    double forcing(const Point<2> &p) const
    {
      const double x = p[0];
      const double t = 10 * p[1] + 5 * x * x;
      const double c = std::cos(t);
      const double gx = 1 + 10 * x * c;
      const double gy = 10 * c;
      const double laplacian = 10 * c - 100 * (1 + x * x) * std::sin(t);
      return -value(p) * (laplacian + gx * gx + gy * gy);
    }
  };

  void study(const bool adaptive, const unsigned int budget, const unsigned int cycles)
  {
    Triangulation<2> mesh;
    GridGenerator::hyper_cube(mesh, -1, 1);
    mesh.refine_global(2);
    const FE_Q<2> fe(1);
    const Exact exact;
    DoFHandler<2> dofs(mesh);
    const Point<2> observation(0.5, 0.5);

    for (unsigned int cycle = 0; cycle < cycles; ++cycle)
      {
        dofs.distribute_dofs(fe);
        AffineConstraints<double> constraints;
        DoFTools::make_hanging_node_constraints(dofs, constraints);
        VectorTools::interpolate_boundary_values(dofs, 0, exact, constraints);
        constraints.close();
        DynamicSparsityPattern dynamic_pattern(dofs.n_dofs());
        DoFTools::make_sparsity_pattern(dofs, dynamic_pattern, constraints, false);
        SparsityPattern pattern;
        pattern.copy_from(dynamic_pattern);
        SparseMatrix<double> matrix(pattern);
        Vector<double> rhs(dofs.n_dofs()), solution(dofs.n_dofs());
        FEValues<2> values(fe, QGauss<2>(4),
                           update_values | update_gradients | update_quadrature_points |
                             update_JxW_values);
        FullMatrix<double> local_matrix(fe.n_dofs_per_cell(), fe.n_dofs_per_cell());
        Vector<double> local_rhs(fe.n_dofs_per_cell());
        std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
        std::set<std::string> cell_ids;
        types::global_dof_index observed_index = numbers::invalid_dof_index;

        for (const auto &cell : dofs.active_cell_iterators())
          {
            cell_ids.insert(cell->id().to_string());
            for (const unsigned int vertex : cell->vertex_indices())
              if (cell->vertex(vertex) == observation)
                observed_index = cell->vertex_dof_index(vertex, 0);
            local_matrix = 0;
            local_rhs = 0;
            values.reinit(cell);
            for (const unsigned int q : values.quadrature_point_indices())
              {
                const double load = exact.forcing(values.quadrature_point(q));
                for (const unsigned int i : values.dof_indices())
                  {
                    local_rhs(i) += values.shape_value(i, q) * load * values.JxW(q);
                    for (const unsigned int j : values.dof_indices())
                      local_matrix(i, j) += (values.shape_grad(i, q) *
                                             values.shape_grad(j, q)) * values.JxW(q);
                  }
              }
            cell->get_dof_indices(indices);
            constraints.distribute_local_to_global(local_matrix, local_rhs, indices,
                                                    matrix, rhs, true);
          }

        SolverControl control(1000, 1e-12);
        SolverCG<Vector<double>> solver(control);
        PreconditionSSOR<SparseMatrix<double>> ssor;
        ssor.initialize(matrix, 1.2);
        solver.solve(matrix, solution, rhs, ssor);
        constraints.distribute(solution);
        AssertThrow(observed_index != numbers::invalid_dof_index, ExcInternalError());
        std::cout << (adaptive ? "kelly" : "uniform") << '\t' << mesh.n_active_cells()
                  << '\t' << dofs.n_dofs() << '\t' << solution[observed_index]
                  << '\t' << exact.value(observation);
        for (const auto &id : cell_ids)
          std::cout << '\t' << id;
        std::cout << '\n';

        if (dofs.n_dofs() >= budget || cycle + 1 == cycles)
          break;
        if (adaptive)
          {
            Vector<float> indicators(mesh.n_active_cells());
            KellyErrorEstimator<2>::estimate(dofs, QGauss<1>(2), {}, solution, indicators);
            GridRefinement::refine_and_coarsen_fixed_number(mesh, indicators, 0.30, 0.03);
            mesh.execute_coarsening_and_refinement();
          }
        else
          mesh.refine_global(1);
      }
  }
}

int main(int argc, char **argv)
{
  const bool full = argc == 2 && std::string(argv[1]) == "--full";
  MultithreadInfo::set_thread_limit(1);
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  study(false, full ? 20000 : 1000, full ? 32 : 7);
  study(true, full ? 20000 : 1000, full ? 32 : 7);
}
