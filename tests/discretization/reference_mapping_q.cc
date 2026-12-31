#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/grid/grid_generator.h>

#include <iomanip>
#include <iostream>

int main()
{
  using namespace dealii;
  std::cout << std::setprecision(17);
  for (const bool disk : {false, true})
    for (const unsigned int refinements : {0, 1})
      {
        Triangulation<2> tria;
        if (disk)
          GridGenerator::hyper_ball(tria);
        else
          GridGenerator::hyper_cube(tria);
        tria.refine_global(refinements);
        const FE_Q<2> element(1);
        DoFHandler<2> dofs(tria);
        dofs.distribute_dofs(element);
        for (const unsigned int degree : {1, 2, 3, 4, 6})
          {
            const MappingQ<2> mapping(degree);
            FEValues<2> cell_values(mapping, element, QGauss<2>(3),
                                    update_quadrature_points | update_JxW_values);
            FEFaceValues<2> face_values(mapping, element, QGauss<1>(3),
                                        update_quadrature_points | update_JxW_values |
                                          update_normal_vectors);
            for (const auto &cell : dofs.active_cell_iterators())
              {
                auto print = [&](const auto &values, const int face) {
                  for (const auto q : values.quadrature_point_indices())
                    {
                      const auto point = values.quadrature_point(q);
                      const auto normal = face < 0 ? Tensor<1, 2>{} : values.normal_vector(q);
                      std::cout << disk << ' ' << refinements << ' ' << degree << ' '
                                << cell->active_cell_index() << ' ' << face << ' ' << q << ' '
                                << point[0] << ' ' << point[1] << ' ' << values.JxW(q) << ' '
                                << normal[0] << ' ' << normal[1] << '\n';
                    }
                };
                cell_values.reinit(cell);
                print(cell_values, -1);
                for (const auto f : cell->face_indices())
                  if (cell->face(f)->at_boundary())
                    {
                      face_values.reinit(cell, f);
                      print(face_values, f);
                    }
              }
          }
      }
}
