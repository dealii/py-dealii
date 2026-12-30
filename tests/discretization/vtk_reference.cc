#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>
#include <deal.II/grid/tria.h>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>

int
main(int argc, char **argv)
{
  if (argc != 2 && argc != 4)
    return 1;

  const std::filesystem::path path(argv[1]);
  std::ifstream input(path);
  dealii::Triangulation<2> tria;
  dealii::GridIn<2> reader(tria);
  if (path.extension() == ".vtk")
    reader.read_vtk(input);
  else
    reader.read_vtu(input);

  if (argc == 4)
    {
      if (std::string_view(argv[2]) != "--refine-to-vtu")
        return 1;
      if (tria.get_reference_cells().front().is_hyper_cube())
        {
          tria.begin_active()->set_refine_flag();
          tria.execute_coarsening_and_refinement();
        }
      else
        tria.refine_global(1);
      std::ofstream out(argv[3]);
      dealii::GridOut writer;
      writer.set_flags(dealii::GridOutFlags::Vtu(true));
      writer.write_vtu(tria, out);
    }

  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  std::cout << tria.n_levels() << ' ' << tria.n_cells() << ' '
            << tria.n_active_cells() << ' ' << tria.n_used_vertices() << '\n';
  for (const auto &cell : tria.cell_iterators())
    {
      std::cout << "cell " << cell->id().to_string() << ' ' << cell->level() << ' '
                << cell->n_children() << ' ' << cell->material_id() << ' '
                << cell->manifold_id() << ' ' << cell->measure();
      for (const auto vertex : cell->vertex_indices())
        std::cout << ' ' << cell->vertex(vertex)[0] << ' ' << cell->vertex(vertex)[1];
      std::cout << '\n';
      for (const auto &face : cell->face_iterators())
        std::cout << "face " << face->boundary_id() << ' ' << face->manifold_id()
                  << ' ' << face->center()[0] << ' ' << face->center()[1] << '\n';
    }
}
