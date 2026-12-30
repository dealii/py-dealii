#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/tria.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

// Follow the grid construction and marking in deal.II v9.8.0 examples/step-1.
// Emit a trace using deal.II directly, without the Python runtime wrappers.
int main()
{
  dealii::Triangulation<2> square;
  dealii::GridGenerator::hyper_cube(square);
  square.refine_global(4);
  std::cout << square.n_active_cells() << '\n';

  const dealii::Point<2> center(1, 0);
  constexpr double inner_radius = 0.5;
  constexpr double outer_radius = 1.0;
  dealii::Triangulation<2> annulus;
  dealii::GridGenerator::hyper_shell(annulus, center, inner_radius, outer_radius, 10);

  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  for (unsigned int pass = 0; pass <= 5; ++pass)
    {
      std::cout << annulus.n_active_cells() << '\n';
      for (const auto &cell : annulus.active_cell_iterators())
        for (const auto f : cell->face_indices())
          if (cell->face(f)->at_boundary())
            for (const auto v : cell->face(f)->vertex_indices())
              std::cout << center.distance(cell->face(f)->vertex(v)) << ' ';
      std::cout << '\n';

      if (pass == 5)
        break;
      for (const auto &cell : annulus.active_cell_iterators())
        for (const auto v : cell->vertex_indices())
          if (std::abs(center.distance(cell->vertex(v)) - inner_radius) <= 1e-6 * inner_radius)
            {
              cell->set_refine_flag();
              std::cout << cell->id().to_string() << ' ';
              break;
            }
      std::cout << '\n';
      annulus.execute_coarsening_and_refinement();
    }
}
