#include "../../runtime/cpp/discretization/native_types.templates.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/cell_data.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace
{
  using namespace dealii;

  void
  poisson(const Triangulation<2> &tria,
          const FiniteElement<2> &element,
          const Mapping<2> &mapping,
          const Quadrature<2> &rule)
  {
    DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);
    const auto n = element.n_dofs_per_cell();
    const auto size = dofs.n_dofs();
    FEValues<2> fe(mapping, element, rule,
                   update_values | update_gradients | update_quadrature_points | update_JxW_values);
    FullMatrix<double> stiffness(size, size);
    Vector<double> rhs(size);
    std::vector<types::global_dof_index> indices(n);
    std::cout << tria.n_active_cells() << ' ' << n << ' ' << size << '\n';
    for (const auto &cell : dofs.active_cell_iterators())
      {
        FullMatrix<double> local(n, n);
        Vector<double> load(n);
        cell->get_dof_indices(indices);
        fe.reinit(cell);
        for (const auto q : fe.quadrature_point_indices())
          {
            const auto &p = fe.quadrature_point(q);
            const double f = 2 * (p[0] * (1 - p[0]) + p[1] * (1 - p[1]));
            for (const auto i : fe.dof_indices())
              {
                load[i] += fe.JxW(q) * f * fe.shape_value(i, q);
                for (const auto j : fe.dof_indices())
                  local(i, j) += fe.JxW(q) * (fe.shape_grad(i, q) * fe.shape_grad(j, q));
              }
          }
        std::cout << cell->active_cell_index();
        for (const auto index : indices)
          std::cout << ' ' << index;
        for (const auto i : fe.dof_indices())
          {
            std::cout << ' ' << load[i];
            rhs[indices[i]] += load[i];
            for (const auto j : fe.dof_indices())
              {
                std::cout << ' ' << local(i, j);
                stiffness(indices[i], indices[j]) += local(i, j);
              }
          }
        std::cout << '\n';
      }

    // Solve the independent free system with zero boundary lifting. Emit
    // raw and reconstructed values in the native DoFHandler order.
    const auto boundary = DoFTools::extract_boundary_dofs(dofs);
    std::vector<types::global_dof_index> free;
    for (types::global_dof_index i = 0; i < size; ++i)
      if (!boundary.is_element(i))
        free.push_back(i);
    FullMatrix<double> reduced(free.size(), free.size());
    Vector<double> reduced_rhs(free.size()), reduced_solution(free.size()), solution(size);
    for (unsigned int i = 0; i < free.size(); ++i)
      {
        reduced_rhs[i] = rhs[free[i]];
        for (unsigned int j = 0; j < free.size(); ++j)
          reduced(i, j) = stiffness(free[i], free[j]);
      }
    reduced.gauss_jordan();
    reduced.vmult(reduced_solution, reduced_rhs);
    for (unsigned int i = 0; i < free.size(); ++i)
      solution[free[i]] = reduced_solution[i];
    for (types::global_dof_index i = 0; i < size; ++i)
      {
        std::cout << boundary.is_element(i) << ' ' << solution[i] << ' ' << rhs[i];
        for (types::global_dof_index j = 0; j < size; ++j)
          std::cout << ' ' << stiffness(i, j);
        std::cout << '\n';
      }
  }

  void
  reject_mixed_grid()
  {
    py_dealii::TriangulationHandle<2, 2> owner;
    // The test owns this mutable object. The public generators accept only
    // homogeneous grids, so populate the fixture directly through deal.II.
    auto &tria = const_cast<Triangulation<2> &>(owner.native());
    const std::vector<Point<2>> points = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {2, 0.5}};
    CellData<2> quad, tri;
    quad.vertices = {0, 1, 2, 3};
    tri.vertices = {1, 4, 3};
    tria.create_triangulation(points, {quad, tri}, {});
    try
      {
        owner.reference_cell();
      }
    catch (const std::invalid_argument &error)
      {
        if (std::string_view(error.what()) == "mixed reference cells are unsupported")
          return;
        throw;
      }
    throw std::runtime_error("A mixed grid was accepted");
  }
}

int
main(int argc, char **argv)
{
  if (argc == 2 && std::string_view(argv[1]) == "mixed")
    {
      reject_mixed_grid();
      return 0;
    }
  if (argc != 3)
    return 1;

  const std::string_view cell(argv[1]), degree_arg(argv[2]);
  if ((cell != "triangle" && cell != "quadrilateral") ||
      (degree_arg != "1" && degree_arg != "2"))
    return 1;

  const unsigned int degree = degree_arg == "1" ? 1 : 2;
  const Point<2> lower, upper(1., 1.);
  Triangulation<2> tria;
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  if (cell == "triangle")
    {
      GridGenerator::subdivided_hyper_rectangle_with_simplices(tria, {2, 2}, lower, upper, true);
      poisson(tria, FE_SimplexP<2>(degree), get_default_linear_mapping(tria), QGaussSimplex<2>(4));
    }
  else
    {
      GridGenerator::subdivided_hyper_rectangle(tria, {2, 2}, lower, upper, true);
      poisson(tria, FE_Q<2>(degree), MappingQ1<2>(), QGauss<2>(4));
    }
}
