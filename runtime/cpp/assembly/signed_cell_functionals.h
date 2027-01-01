#ifndef PY_DEALII_SIGNED_CELL_FUNCTIONALS_H
#define PY_DEALII_SIGNED_CELL_FUNCTIONALS_H

#include "discretization/interior_faces.h"

#include <vector>

namespace py_dealii::assembly
{
  // The iterator visits each conforming face or hanging subface once.
  // Each adjacent active cell receives one half of its signed integral.
  template <int dim, class Mesh, class Evaluator>
  void
  add_interior_functionals(const Mesh &mesh,
                           Evaluator &evaluate,
                           std::vector<double> &contributions)
  {
    InteriorFaces<dim, Mesh> faces(mesh);
    while (const auto face = faces.next())
      {
        const double share = 0.5 * evaluate.assemble(*face)[0].functional;
        contributions.at(face->plus.cell->active_cell_index()) += share;
        contributions.at(face->minus.cell->active_cell_index()) += share;
      }
  }
}

#endif
