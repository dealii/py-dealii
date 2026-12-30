#include "discretization/native_types.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  void
  compare(const double actual, const double expected, const char *entry)
  {
    if (!(std::abs(actual - expected) < 1e-12))
      throw std::runtime_error(std::string(entry) + " mismatch");
  }

  void
  check_cube()
  {
    const auto mesh = std::make_shared<py_dealii::TriangulationHandle<3, 3>>();
    mesh->subdivided_hyper_rectangle({2, 1, 1}, {0, 0, 0}, {1, 1, 1}, true);
    py_dealii::DofLayoutHandle<3, 3> layout(mesh);
    const auto element = std::make_shared<dealii::FE_Q<3>>(2);
    layout.distribute_dofs(element);
    const auto &dofs = layout.native();
    const auto &mapping = dealii::get_default_linear_mapping(mesh->native());
    if (mesh->reference_cell() != "hexahedron" || dofs.n_dofs() != 45 ||
        element->n_dofs_per_cell() != 27)
      throw std::runtime_error("unexpected hexahedron layout");

    const auto support_points = dealii::DoFTools::map_dofs_to_support_points(mapping, dofs);
    const auto &reference_nodes = element->get_unit_support_points();
    std::vector<dealii::types::global_dof_index> indices(element->n_dofs_per_cell());
    const dealii::QGauss<3> cell_rule(3);
    const dealii::QGauss<2> face_rule(3);
    dealii::FEValues<3> cells(mapping, *element, cell_rule, dealii::update_JxW_values);
    dealii::FEFaceValues<3> faces(mapping, *element, face_rule,
                                 dealii::update_JxW_values | dealii::update_normal_vectors);
    std::array<double, 6> face_measure{};
    double volume = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      {
        cell->get_dof_indices(indices);
        for (const auto i : cells.dof_indices())
          for (unsigned int axis = 0; axis < 3; ++axis)
            compare(support_points.at(indices[i])[axis],
                    mapping.transform_unit_to_real_cell(cell, reference_nodes[i])[axis],
                    "local support-point order");

        cells.reinit(cell);
        for (const auto q : cells.quadrature_point_indices())
          volume += cells.JxW(q);

        for (const auto face : cell->face_indices())
          if (cell->face(face)->at_boundary())
            {
              const auto id = cell->face(face)->boundary_id();
              faces.reinit(cell, face);
              for (const auto q : faces.quadrature_point_indices())
                {
                  face_measure.at(id) += faces.JxW(q);
                  for (unsigned int axis = 0; axis < 3; ++axis)
                    compare(faces.normal_vector(q)[axis],
                            axis == id / 2 ? (id % 2 == 0 ? -1 : 1) : 0,
                            "outward face normal");
                }
            }
      }
    compare(volume, 1, "cube volume");
    for (const auto area : face_measure)
      compare(area, 1, "cube face measure");
  }
} // namespace

int
main()
{
  try
    {
      check_cube();
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
