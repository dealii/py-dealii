#include "discretization/native_types.h"
#include "discretization/tagged_connectivity.h"

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <stdexcept>

namespace
{
  using namespace dealii;
  using namespace py_dealii;
  using Kind = TaggedConnectivity::CellKind;

  void
  check(const bool valid, const char *description)
  {
    if (!valid)
      throw std::runtime_error(description);
  }

  std::set<std::array<double, 2>>
  vertices(const Triangulation<2>::active_cell_iterator &cell)
  {
    std::set<std::array<double, 2>> result;
    for (const unsigned int i : cell->vertex_indices())
      result.insert({cell->vertex(i)[0], cell->vertex(i)[1]});
    return result;
  }

  void
  compare_with_generated_grid(const Kind kind)
  {
    Triangulation<2> reference;
    if (kind == Kind::triangle)
      GridGenerator::subdivided_hyper_rectangle_with_simplices(
        reference, {1, 1}, Point<2>(0., 0.), Point<2>(1., 1.));
    else
      GridGenerator::subdivided_hyper_rectangle(
        reference, {2, 1}, Point<2>(0., 0.), Point<2>(2., 1.));
    GridTools::transform([](const Point<2> &p) {
      return Point<2>(p[0] + 0.25 * p[1], p[1] + 0.125 * p[0]);
    }, reference);

    // Flatten in reverse vertex order and add one unused point.
    std::vector<double> points;
    for (auto point = reference.get_vertices().rbegin(); point != reference.get_vertices().rend(); ++point)
      points.insert(points.end(), {(*point)[0], (*point)[1]});
    points.insert(points.end(), {-10., -10.});
    const auto source_index = [&](const unsigned int vertex) {
      return static_cast<std::int64_t>(reference.n_vertices() - 1 - vertex);
    };

    std::vector<std::int64_t> cells, materials, cell_manifolds, boundaries, boundary_ids,
      boundary_manifolds;
    std::map<types::material_id, Triangulation<2>::active_cell_iterator> expected;
    unsigned int line = 0;
    for (const auto &cell : reference.active_cell_iterators())
      {
        cell->set_material_id(17 + cell->active_cell_index());
        cell->set_manifold_id(41 + cell->active_cell_index());
        expected.emplace(cell->material_id(), cell);
        materials.push_back(cell->material_id());
        cell_manifolds.push_back(cell->manifold_id());

        std::vector<std::int64_t> perimeter;
        for (const auto vertex : cell->vertex_indices())
          perimeter.push_back(source_index(cell->vertex_index(vertex)));
        if (kind == Kind::quadrilateral)
          std::swap(perimeter[2], perimeter[3]);
        if (cell->active_cell_index() == 0)
          std::reverse(perimeter.begin(), perimeter.end());
        std::rotate(perimeter.begin(), perimeter.begin() + 1, perimeter.end());
        cells.insert(cells.end(), perimeter.begin(), perimeter.end());

        for (const auto &face : cell->face_iterators())
          if (face->at_boundary() && line++ % 2 == 0)
            {
              face->set_boundary_id(21 + line);
              face->set_manifold_id(101 + line);
              boundaries.insert(boundaries.end(), {source_index(face->vertex_index(1)),
                                                   source_index(face->vertex_index(0))});
              boundary_ids.push_back(face->boundary_id());
              boundary_manifolds.push_back(face->manifold_id());
            }
      }

    Mesh mesh;
    mesh.create_from_tagged_connectivity({kind, points, cells, materials, boundaries,
                                          boundary_ids, cell_manifolds, boundary_manifolds});
    check(mesh.generation() == 1, "mesh generation must advance once");
    check(mesh.native().n_vertices() == reference.n_vertices(), "unused vertices were retained");
    check(mesh.native().n_active_cells() == expected.size(), "incorrect active cell count");
    for (const auto &cell : mesh.native().active_cell_iterators())
      {
        const auto &original = expected.at(cell->material_id());
        check(vertices(cell) == vertices(original), "incorrect cell incidence");
        check(std::abs(cell->measure() - original->measure()) < 1e-14, "incorrect cell measure");
        check(cell->manifold_id() == original->manifold_id(), "incorrect cell manifold ID");
        for (const auto f : cell->face_indices())
          {
            const auto face = cell->face(f);
            const auto original_faces = original->face_iterators();
            const auto found = std::find_if(original_faces.begin(), original_faces.end(),
                                            [&](const auto &other) {
              return other->center().distance(face->center()) < 1e-14;
            });
            check(found != original_faces.end(), "missing reference edge");
            check(face->boundary_id() == (*found)->boundary_id(), "incorrect edge boundary ID");
            check(face->manifold_id() == (*found)->manifold_id(), "incorrect edge manifold ID");
            if (!face->at_boundary())
              check(cell->neighbor(f)->material_id() != cell->material_id(), "missing material interface");
          }
      }
  }
}

int main()
{
  compare_with_generated_grid(Kind::quadrilateral);
  compare_with_generated_grid(Kind::triangle);
}
