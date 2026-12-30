#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/tria.h>

#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

int main(int argc, char **argv)
{
  if (argc != 2)
    return 1;

  dealii::Triangulation<2> tria;
  dealii::GridIn<2> reader(tria);
  std::ifstream input(argv[1]);
  reader.read_ucd(input);

  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  std::cout << tria.n_active_cells() << ' ' << tria.n_used_vertices() << '\n';
  for (const auto &cell : tria.active_cell_iterators())
    {
      std::cout << "cell " << cell->material_id();
      for (const auto vertex : cell->vertex_indices())
        std::cout << ' ' << cell->vertex(vertex)[0] << ' ' << cell->vertex(vertex)[1];
      std::cout << '\n';
      for (const auto &face : cell->face_iterators())
        if (face->at_boundary())
          std::cout << "boundary " << face->boundary_id() << ' ' << face->center()[0]
                    << ' ' << face->center()[1] << '\n';
    }
}
