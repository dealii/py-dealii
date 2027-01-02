#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

using namespace dealii;

int main()
{
  Triangulation<3> mesh;
  GridGenerator::cylinder_shell(mesh, 3., .8, 1.);
  for (const auto &cell : mesh.active_cell_iterators())
    for (const auto &face : cell->face_iterators())
      if (face->at_boundary())
        {
          const auto center = face->center();
          if (center[2] == 0.)
            face->set_boundary_id(0);
          else if (center[2] == 3.)
            face->set_boundary_id(1);
          else
            face->set_boundary_id(std::hypot(center[0], center[1]) < .9 ? 2 : 3);
        }

  const FE_Q<3> fe(1);
  DoFHandler<3> dofs(mesh);
  const QGauss<3> rule(2);
  FEValues<3> values(fe, rule, update_JxW_values);
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (unsigned int cycle = 0; cycle < 2; ++cycle)
    {
      dofs.distribute_dofs(fe);
      std::array<unsigned int, 4> counts{};
      double min_det = std::numeric_limits<double>::max();
      double volume = 0.;
      double wall_radius_error = 0.;
      for (const auto &cell : dofs.active_cell_iterators())
        {
          values.reinit(cell);
          for (const unsigned int q : values.quadrature_point_indices())
            {
              volume += values.JxW(q);
              min_det = std::min(min_det, values.JxW(q) / rule.weight(q));
            }
          for (const auto &face : cell->face_iterators())
            if (face->at_boundary())
              {
                const auto id = face->boundary_id();
                ++counts.at(id);
                if (id < 2)
                  continue;
                for (const auto index : face->vertex_indices())
                  {
                    const auto point = face->vertex(index);
                    const double error = std::abs(std::hypot(point[0], point[1]) -
                                                  (id == 2 ? .8 : 1.));
                    wall_radius_error = std::max(wall_radius_error, error);
                  }
              }
        }
      std::array<unsigned int, 2> wall_vertices{};
      for (unsigned int i = 0; i < mesh.get_vertices().size(); ++i)
        if (mesh.get_used_vertices()[i])
          {
            const auto &point = mesh.get_vertices()[i];
            const double radius = std::hypot(point[0], point[1]);
            wall_vertices[0] += std::abs(radius - .8) < 1e-12;
            wall_vertices[1] += std::abs(radius - 1.) < 1e-12;
          }
      std::cout << mesh.n_active_cells() << ' ' << mesh.n_used_vertices();
      for (const auto count : counts)
        std::cout << ' ' << count;
      for (const auto count : wall_vertices)
        std::cout << ' ' << count;
      std::cout << ' ' << min_det << ' ' << volume << ' ' << wall_radius_error << '\n';
      if (cycle == 0)
        mesh.refine_global(1);
    }
}
