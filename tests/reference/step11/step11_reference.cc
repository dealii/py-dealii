#include <deal.II/base/function_lib.h>
#include <deal.II/base/multithread_info.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>

using namespace dealii;

namespace
{
  void study(const unsigned int degree, const unsigned int cycles)
  {
    Triangulation<2> mesh;
    GridGenerator::hyper_ball(mesh);
    const FE_Q<2> element(1);
    const MappingQ<2> mapping(degree);
    DoFHandler<2> dofs(mesh);
    const unsigned int q = std::max(2u, (degree + 2) / 2);

    for (unsigned int cycle = 0; cycle < cycles; ++cycle)
      {
        dofs.distribute_dofs(element);
        const auto boundary = DoFTools::extract_boundary_dofs(dofs);
        const auto pivot = boundary.nth_index_in_set(0);
        std::vector<std::pair<types::global_dof_index, double>> row;
        for (const auto index : boundary)
          if (index != pivot)
            row.emplace_back(index, -1.);
        AffineConstraints<double> constraints;
        constraints.add_constraint(pivot, row);
        constraints.close();

        DynamicSparsityPattern dynamic_pattern(dofs.n_dofs());
        DoFTools::make_sparsity_pattern(dofs, dynamic_pattern);
        constraints.condense(dynamic_pattern);
        SparsityPattern pattern;
        pattern.copy_from(dynamic_pattern);
        SparseMatrix<double> matrix(pattern);
        Vector<double> rhs(dofs.n_dofs()), flux(dofs.n_dofs()), solution(dofs.n_dofs());

        MatrixTools::create_laplace_matrix(mapping, dofs, QGauss<2>(q), matrix);
        VectorTools::create_right_hand_side(mapping, dofs, QGauss<2>(q),
                                            Functions::ConstantFunction<2>(-2.), rhs);
        VectorTools::create_boundary_right_hand_side(mapping, dofs, QGauss<1>(q),
                                                     Functions::ConstantFunction<2>(1.), flux);
        rhs += flux;
        const double defect = std::accumulate(rhs.begin(), rhs.end(), 0.);
        constraints.condense(matrix);
        constraints.condense(rhs);

        SolverControl control(1000, 1e-12);
        SolverCG<Vector<double>> cg(control);
        PreconditionSSOR<SparseMatrix<double>> ssor;
        ssor.initialize(matrix, 1.2);
        cg.solve(matrix, solution, rhs, ssor);
        constraints.distribute(solution);
        double boundary_sum = 0.;
        for (const auto index : boundary)
          boundary_sum += solution[index];

        Vector<double> errors(mesh.n_active_cells());
        VectorTools::integrate_difference(mapping, dofs, solution, Functions::ZeroFunction<2>(),
                                          errors, QGauss<2>(q + 1), VectorTools::H1_seminorm);
        const double seminorm = VectorTools::compute_global_error(mesh, errors,
                                                                  VectorTools::H1_seminorm);
        const double center = VectorTools::point_value(mapping, dofs, solution, Point<2>());
        std::cout << degree << '\t' << cycle << '\t' << mesh.n_active_cells() << '\t'
                  << dofs.n_dofs() << '\t' << boundary.n_elements() << '\t' << defect << '\t'
                  << seminorm << '\t' << center << '\t' << boundary_sum << '\n';
        if (cycle + 1 < cycles)
          mesh.refine_global();
      }
  }
}

int main(int argc, char **argv)
{
  const bool full = argc == 2 && std::string(argv[1]) == "--full";
  MultithreadInfo::set_thread_limit(1);
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (const unsigned int degree : {1u, 2u, 3u})
    study(degree, full ? 6 : 2);
}
