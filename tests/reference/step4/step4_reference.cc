#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/numerics/matrix_tools.h>
#include <deal.II/numerics/vector_tools.h>

#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace dealii;

template <int dim>
double
load(const Point<dim> &point)
{
  double result = 0.;
  for (unsigned int axis = 0; axis < dim; ++axis)
    result += 4. * point[axis] * point[axis] * point[axis] * point[axis];
  return result;
}

template <int dim>
class BoundaryValues : public Function<dim>
{
public:
  double value(const Point<dim> &point, const unsigned int = 0) const override
  {
    return point.square();
  }
};

template <int dim>
void
run()
{
  Triangulation<dim> tria;
  GridGenerator::hyper_cube(tria, -1., 1.);
  tria.refine_global(4);
  const FE_Q<dim> element(1);
  DoFHandler<dim> dofs(tria);
  dofs.distribute_dofs(element);
  const MappingQ1<dim> mapping;
  FEValues<dim> fe(mapping, element, QGauss<dim>(2),
                   update_values | update_gradients | update_quadrature_points | update_JxW_values);
  FEValues<dim> integration(mapping, element, QGauss<dim>(3),
                            update_quadrature_points | update_JxW_values);

  DynamicSparsityPattern pattern(dofs.n_dofs());
  DoFTools::make_sparsity_pattern(dofs, pattern);
  SparsityPattern sparsity;
  sparsity.copy_from(pattern);
  SparseMatrix<double> matrix(sparsity);
  Vector<double> rhs(dofs.n_dofs()), solution(dofs.n_dofs());
  const auto local_size = element.n_dofs_per_cell();
  FullMatrix<double> cell_matrix(local_size, local_size);
  Vector<double> cell_rhs(local_size);
  std::vector<types::global_dof_index> indices(local_size);
  long double exact_integral = 0.;
  for (const auto &cell : dofs.active_cell_iterators())
    {
      fe.reinit(cell);
      integration.reinit(cell);
      for (const auto q : integration.quadrature_point_indices())
        exact_integral += load(integration.quadrature_point(q)) * integration.JxW(q);

      cell_matrix = 0.;
      cell_rhs = 0.;
      for (const auto q : fe.quadrature_point_indices())
        for (const auto i : fe.dof_indices())
          {
            cell_rhs(i) += fe.shape_value(i, q) * load(fe.quadrature_point(q)) * fe.JxW(q);
            for (const auto j : fe.dof_indices())
              cell_matrix(i, j) += (fe.shape_grad(i, q) * fe.shape_grad(j, q)) * fe.JxW(q);
          }
      cell->get_dof_indices(indices);
      matrix.add(indices, cell_matrix);
      rhs.add(indices, cell_rhs);
    }

  double load_integral = 0.;
  for (const double value : rhs)
    load_integral += value;
  std::map<types::global_dof_index, double> boundary;
  VectorTools::interpolate_boundary_values(mapping, dofs, 0, BoundaryValues<dim>(), boundary);
  // Eliminate Dirichlet rows independently of the Python AffineConstraints path.
  MatrixTools::apply_boundary_values(boundary, matrix, solution, rhs);
  SolverControl control(1000, 1.e-12);
  SolverCG<Vector<double>>(control).solve(matrix, solution, rhs, PreconditionIdentity());
  Vector<double> residual(dofs.n_dofs());
  matrix.vmult(residual, solution);
  residual -= rhs;
  for (const auto &[index, value] : boundary)
    residual[index] = 0.;

  std::cout << std::setprecision(17)
            << tria.n_active_cells() << ' ' << tria.n_cells() << ' ' << dofs.n_dofs() << ' '
            << boundary.size() << ' ' << load_integral << ' ' << exact_integral << ' '
            << control.last_step() << ' ' << residual.l2_norm() << '\n';
  const auto points = DoFTools::map_dofs_to_support_points(mapping, dofs);
  for (types::global_dof_index index = 0; index < dofs.n_dofs(); ++index)
    {
      for (unsigned int axis = 0; axis < dim; ++axis)
        std::cout << points.at(index)[axis] << ' ';
      std::cout << solution[index] << '\n';
    }
}

int main(int argc, char **argv)
{
  if (argc == 2 && std::string(argv[1]) == "2")
    run<2>();
  else if (argc == 2 && std::string(argv[1]) == "3")
    run<3>();
  else
    {
      std::cerr << "usage: step4_reference 2|3\n";
      return 2;
    }
}
