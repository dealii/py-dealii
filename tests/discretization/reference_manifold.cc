#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/manifold_lib.h>

#include <cmath>
#include <iomanip>
#include <iostream>

namespace
{
  void
  trace(const dealii::Point<2> &center, const double radius)
  {
    dealii::Triangulation<2> tria;
    const double half_side = radius / std::sqrt(2.);
    dealii::GridGenerator::subdivided_hyper_rectangle(
      tria, {1, 1}, dealii::Point<2>(center[0] - half_side, center[1] - half_side),
      dealii::Point<2>(center[0] + half_side, center[1] + half_side), true);

    // The four coarse vertices lie on the circle. Curvature enters only
    // through the manifold used to place the next boundary vertices.
    constexpr dealii::types::manifold_id id = 17;
    tria.set_all_manifold_ids_on_boundary(id);
    tria.set_manifold(id, dealii::SphericalManifold<2>(center));

    for (unsigned int level = 0; level <= 3; ++level)
      {
        std::cout << tria.n_active_cells() << '\n';
        for (const auto &cell : tria.active_cell_iterators())
          {
            std::cout << cell->id().to_string();
            for (const auto v : cell->vertex_indices())
              std::cout << ' ' << cell->vertex(v)[0] << ' ' << cell->vertex(v)[1];
            for (const auto f : cell->face_indices())
              std::cout << ' ' << (cell->face(f)->at_boundary() ?
                static_cast<int>(cell->face(f)->boundary_id()) : -1);
            std::cout << '\n';
          }
        if (level != 3)
          tria.refine_global(1);
      }
  }
  void
  trace_single_face()
  {
    dealii::Triangulation<2> tria;
    dealii::GridGenerator::subdivided_hyper_rectangle(
      tria, {5, 5}, dealii::Point<2>(), dealii::Point<2>(1., 1.));
    for (const auto &face : tria.active_face_iterators())
      if (face->at_boundary() &&
          face->center().distance(dealii::Point<2>(0.5, 0.)) < 1e-14)
        {
          face->set_boundary_id(1);
          face->set_manifold_id(1);
        }
    tria.set_manifold(1, dealii::SphericalManifold<2>(dealii::Point<2>(0.5, 0.3)));
    tria.refine_global(1);
    for (const auto &cell : tria.active_cell_iterators())
      {
        std::cout << cell->id().to_string();
        for (const auto v : cell->vertex_indices())
          std::cout << ' ' << cell->vertex(v)[0] << ' ' << cell->vertex(v)[1];
        for (const auto f : cell->face_indices())
          {
            const auto face = cell->face(f);
            std::cout << ' ' << face->manifold_id() << ' '
                      << (face->at_boundary() ? static_cast<int>(face->boundary_id()) : -1);
          }
        std::cout << '\n';
      }
  }
} // namespace

int
main()
{
  std::cout << std::setprecision(17);
  trace(dealii::Point<2>(), 1.);
  trace(dealii::Point<2>(2.5, -1.25), 0.4);
  trace_single_face();
}
