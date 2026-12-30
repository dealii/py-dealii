#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace
{
  void
  emit(const char *stage, const dealii::Triangulation<2> &mesh)
  {
    for (const auto &cell : mesh.cell_iterators())
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary())
          std::cout << stage << ' ' << cell->level() << ' '
                    << cell->center()[0] << ' ' << cell->center()[1] << ' '
                    << face->center()[0] << ' ' << face->center()[1] << ' '
                    << face->boundary_id() << '\n';
  }

  bool
  in_corner(const dealii::Point<2> &point)
  {
    return point[0] < -0.875 && point[1] < -0.875;
  }
} // namespace

int
main()
{
  dealii::Triangulation<2> mesh;
  dealii::GridGenerator::hyper_cube(mesh, -1., 1.);
  mesh.refine_global(3);
  for (const auto &cell : mesh.cell_iterators())
    for (const auto &face : cell->face_iterators())
      if (face->at_boundary() && (std::abs(face->center()[0] + 1.) < 1e-12 ||
                                  std::abs(face->center()[1] + 1.) < 1e-12))
        face->set_boundary_id(1);

  std::array<unsigned int, 2> count{};
  std::array<double, 2> length{};
  for (const auto &cell : mesh.active_cell_iterators())
    for (const auto &face : cell->face_iterators())
      if (face->at_boundary())
        {
          ++count.at(face->boundary_id());
          length.at(face->boundary_id()) += face->measure();
        }
  if (count != std::array<unsigned int, 2>{16, 16} ||
      length != std::array<double, 2>{4., 4.})
    throw std::runtime_error("unexpected active boundary counts or lengths");

  std::cout << std::setprecision(17);
  emit("initial", mesh);
  mesh.refine_global(1);
  emit("global", mesh);

  unsigned int marked = 0;
  for (const auto &cell : mesh.active_cell_iterators())
    if (in_corner(cell->center()))
      {
        cell->set_refine_flag();
        ++marked;
      }
  if (marked != 1)
    throw std::runtime_error("expected one cell to refine");
  mesh.execute_coarsening_and_refinement();
  emit("local", mesh);

  unsigned int coarsen = 0;
  for (const auto &cell : mesh.active_cell_iterators())
    if (cell->level() == 5 && in_corner(cell->center()))
      {
        cell->set_coarsen_flag();
        ++coarsen;
      }
  if (coarsen != 4)
    throw std::runtime_error("expected the four children to coarsen");
  mesh.execute_coarsening_and_refinement();
  if (mesh.n_active_cells() != 256)
    throw std::runtime_error("expected the children to coarsen into their parent");
  emit("coarsened", mesh);
}
