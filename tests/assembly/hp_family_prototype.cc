#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/hp/fe_collection.h>
#include <deal.II/hp/fe_values.h>
#include <deal.II/hp/q_collection.h>

#include <array>
#include <cmath>
#include <iostream>
#include <iterator>

namespace
{
  constexpr int dim = 2;

  double diagonal_stiffness(const dealii::FEValues<dim> &values)
  {
    double result = 0.;
    for (unsigned int q = 0; q < values.n_quadrature_points; ++q)
      result += values.shape_grad(0, q).norm_square() * values.JxW(q);
    return result;
  }
}

int main()
{
  using namespace dealii;
  hp::FECollection<dim> family;
  hp::QCollection<dim> cell_rules;
  hp::QCollection<dim - 1> face_rules;
  for (unsigned int degree = 2; degree <= 7; ++degree)
    {
      family.push_back(FE_Q<dim>(degree));
      cell_rules.push_back(QGauss<dim>(degree + 1));
      face_rules.push_back(QGauss<dim - 1>(degree + 2));
    }

  Triangulation<dim> mesh;
  GridGenerator::subdivided_hyper_rectangle(mesh, {2, 1}, Point<dim>(), Point<dim>(2., 1.));
  DoFHandler<dim> dofs(mesh);
  const auto left = dofs.begin_active();
  const auto right = std::next(left);
  const std::array<unsigned int, 2> initial{{0, 5}};
  const auto flags = update_gradients | update_JxW_values;
  hp::FEValues<dim> dispatch(family, cell_rules, flags);
  hp::FEFaceValues<dim> face_dispatch(family, face_rules, flags);
  for (const bool swapped : {false, true})
    {
      left->set_active_fe_index(initial[swapped]);
      right->set_active_fe_index(initial[!swapped]);
      dofs.distribute_dofs(family);
      for (const auto &cell : dofs.active_cell_iterators())
        {
          const auto index = cell->active_fe_index();
          const unsigned int degree = index + 2;
          dispatch.reinit(cell);
          const auto &actual = dispatch.get_present_fe_values();
          FEValues<dim> fixed(family[index], cell_rules[index], flags);
          fixed.reinit(cell);
          face_dispatch.reinit(cell, 0);
          const auto &face = face_dispatch.get_present_fe_values();
          if (cell->get_fe().n_dofs_per_cell() != (degree + 1) * (degree + 1)
              || actual.n_quadrature_points != (degree + 1) * (degree + 1)
              || face.n_quadrature_points != degree + 2
              || std::abs(diagonal_stiffness(actual) - diagonal_stiffness(fixed)) > 1e-13)
            return 1;
        }
      if (mesh.n_active_cells() != 2 || left->active_fe_index() != initial[swapped])
        return 2;
    }

  hp::FECollection<dim> heterogeneous(FE_Nothing<dim>(), FE_Q<dim>(2), FE_DGQ<dim>(0),
                                     FE_Q<dim>(1), FE_DGQ<dim>(1));
  if (heterogeneous[0].n_dofs_per_cell() != 0
      || heterogeneous[1].n_dofs_per_cell() != 9
      || heterogeneous[2].n_dofs_per_cell() != 1
      || heterogeneous[3].degree != heterogeneous[4].degree
      || heterogeneous[3].get_name() == heterogeneous[4].get_name())
    return 3;
  const FESystem<dim> inactive(FE_Q<dim>(2), 1, FE_Nothing<dim>(), 1);
  if (inactive.n_components() != 2 || inactive.n_dofs_per_cell() != 9)
    return 4;
  for (unsigned int i = 0; i < inactive.n_dofs_per_cell(); ++i)
    if (inactive.system_to_component_index(i).first != 0)
      return 5;

  std::cout << "Q2/Q7 keep their ordered FE identities across an index-only layout rebuild\n";
}
