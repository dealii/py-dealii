#include "tagged_connectivity.h"
#include "native_types.h"

#include <deal.II/grid/cell_data.h>
#include <deal.II/grid/grid_tools_topology.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace py_dealii
{
  namespace
  {
    using Edge = std::pair<unsigned int, unsigned int>;

    struct Incidence
    {
      bool forward;
      bool shared = false;
    };

    void
    check_tag_count(const dealii::ArrayView<const std::int64_t> tags, const std::size_t count,
                    const char *name)
    {
      if (!tags.empty() && tags.size() != count)
        throw std::invalid_argument(std::string(name) + " must have one entry per row");
    }

    template <typename Id>
    Id
    checked_tag(const dealii::ArrayView<const std::int64_t> tags, const std::size_t row,
                const Id default_value, const Id maximum, const char *name)
    {
      if (tags.empty())
        return default_value;
      const auto value = tags[row];
      if (value < 0 || static_cast<std::uint64_t>(value) > maximum)
        throw std::invalid_argument(std::string(name) + " out of range at row " +
                                    std::to_string(row));
      return static_cast<Id>(value);
    }

    unsigned int
    checked_vertex(const std::int64_t index, const std::size_t n_points, const char *name,
                   const std::size_t row)
    {
      if (index < 0 || static_cast<std::uint64_t>(index) >= n_points)
        throw std::invalid_argument(std::string(name) + " vertex index out of range at row " +
                                    std::to_string(row));
      return static_cast<unsigned int>(index);
    }

    bool
    is_counterclockwise(const std::vector<dealii::Point<2>> &points,
                        const std::array<unsigned int, 4> &corners,
                        const unsigned int count, const std::size_t row)
    {
      bool counterclockwise = false;
      for (unsigned int i = 0; i < count; ++i)
        {
          const auto a = points[corners[(i + 1) % count]] - points[corners[i]];
          const auto b = points[corners[(i + 2) % count]] - points[corners[(i + 1) % count]];
          const double turn = a[0] * b[1] - a[1] * b[0];
          if (!std::isfinite(turn) || turn == 0)
            throw std::invalid_argument("degenerate or nonfinite cell at row " + std::to_string(row));
          if (i == 0)
            counterclockwise = turn > 0;
          else if ((turn > 0) != counterclockwise)
            throw std::invalid_argument("cell must be strictly convex in perimeter order at row " +
                                        std::to_string(row));
        }
      return counterclockwise;
    }
  }

  template <>
  void
  TriangulationHandle<2, 2>::create_from_tagged_connectivity(const TaggedConnectivity &data)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");

    const unsigned int corners_per_cell = data.vertices_per_cell();
    const auto n_points = data.points.size() / 2;
    const auto n_cells = data.cells.size() / corners_per_cell;
    const auto n_boundaries = data.boundaries.size() / 2;
    if (data.points.size() % 2 || data.cells.size() % corners_per_cell ||
        data.boundaries.size() % 2 || n_cells == 0 || n_points < corners_per_cell)
      throw std::invalid_argument("invalid tagged connectivity shape or empty mesh");
    if (n_points > std::numeric_limits<unsigned int>::max() ||
        n_cells > std::numeric_limits<unsigned int>::max() ||
        n_boundaries > std::numeric_limits<unsigned int>::max())
      throw std::invalid_argument("tagged connectivity exceeds the native index range");
    check_tag_count(data.material_ids, n_cells, "material_ids");
    check_tag_count(data.cell_manifold_ids, n_cells, "cell_manifold_ids");
    check_tag_count(data.boundary_ids, n_boundaries, "boundary_ids");
    check_tag_count(data.boundary_manifold_ids, n_boundaries, "boundary_manifold_ids");

    std::vector<dealii::Point<2>> points;
    points.reserve(n_points);
    for (std::size_t i = 0; i < n_points; ++i)
      {
        const double x = data.points[2 * i], y = data.points[2 * i + 1];
        if (!std::isfinite(x) || !std::isfinite(y))
          throw std::invalid_argument("nonfinite point coordinates at row " + std::to_string(i));
        points.emplace_back(x, y);
      }

    std::vector<dealii::CellData<2>> cells;
    cells.reserve(n_cells);
    std::set<std::array<unsigned int, 4>> unique_cells;
    std::map<Edge, Incidence> edges;
    using namespace dealii;
    for (std::size_t row = 0; row < n_cells; ++row)
      {
        std::array<unsigned int, 4> perimeter{};
        for (unsigned int j = 0; j < corners_per_cell; ++j)
          perimeter[j] = checked_vertex(data.cells[row * corners_per_cell + j], n_points, "cell", row);
        auto sorted = perimeter;
        const auto end = sorted.begin() + corners_per_cell;
        std::sort(sorted.begin(), end);
        if (std::adjacent_find(sorted.begin(), end) != end)
          throw std::invalid_argument("repeated cell corner at row " + std::to_string(row));
        if (!unique_cells.insert(sorted).second)
          throw std::invalid_argument("duplicate bulk cell at row " + std::to_string(row));

        const bool counterclockwise = is_counterclockwise(points, perimeter, corners_per_cell, row);
        for (unsigned int j = 0; j < corners_per_cell; ++j)
          {
            const auto v0 = perimeter[j], v1 = perimeter[(j + 1) % corners_per_cell];
            const bool forward = (v0 < v1) == counterclockwise;
            const auto [edge, inserted] = edges.emplace(std::minmax(v0, v1), Incidence{forward});
            if (!inserted)
              {
                if (edge->second.shared)
                  throw std::invalid_argument("nonmanifold edge at bulk row " + std::to_string(row));
                if (edge->second.forward == forward)
                  throw std::invalid_argument("cells share an edge on the same side at bulk row " +
                                              std::to_string(row));
                edge->second.shared = true;
              }
          }

        auto &cell = cells.emplace_back(corners_per_cell);
        std::copy_n(perimeter.begin(), corners_per_cell, cell.vertices.begin());
        if (corners_per_cell == 4)
          std::swap(cell.vertices[2], cell.vertices[3]); // Perimeter to tensor product order.
        cell.material_id = checked_tag(data.material_ids, row, types::material_id{0},
                                       numbers::invalid_material_id - 1, "material ID");
        cell.manifold_id = checked_tag(data.cell_manifold_ids, row, numbers::flat_manifold_id,
                                       numbers::flat_manifold_id, "cell manifold ID");
      }

    SubCellData subcells;
    subcells.boundary_lines.reserve(n_boundaries);
    std::set<Edge> unique_boundaries;
    for (std::size_t row = 0; row < n_boundaries; ++row)
      {
        const auto a = checked_vertex(data.boundaries[2 * row], n_points, "boundary", row);
        const auto b = checked_vertex(data.boundaries[2 * row + 1], n_points, "boundary", row);
        const Edge key = std::minmax(a, b);
        const auto edge = edges.find(key);
      const bool interior = data.allow_interior_lines && !data.boundary_ids.empty() &&
                            data.boundary_ids[row] == -1;
      if (edge == edges.end() || edge->second.shared != interior)
        throw std::invalid_argument(std::string(interior ?
          "interior record must mark a shared edge at row " :
          "boundary record must mark an exterior edge at row ") + std::to_string(row));
        if (!unique_boundaries.insert(key).second)
          throw std::invalid_argument("duplicate boundary record at row " + std::to_string(row));
        auto &line = subcells.boundary_lines.emplace_back();
        line.vertices[0] = a;
        line.vertices[1] = b;
      line.boundary_id = interior ? numbers::internal_face_boundary_id :
        checked_tag(data.boundary_ids, row, types::boundary_id{0},
                    numbers::internal_face_boundary_id - 1, "boundary ID");
        line.manifold_id = checked_tag(data.boundary_manifold_ids, row, numbers::flat_manifold_id,
                                       numbers::flat_manifold_id, "boundary manifold ID");
      }

    // deal.II's distortion check uses hypercube vertex ordering. The signed
    // turn check above already verifies the affine Jacobian of each triangle.
    Native staged(Native::none, corners_per_cell == 4);
    try
      {
        GridTools::delete_unused_vertices(points, cells, subcells);
        GridTools::invert_cells_with_negative_measure(points, cells);
        if (corners_per_cell == 4)
          GridTools::consistently_order_cells(cells);
        staged.create_triangulation(points, cells, subcells);
      }
    catch (const ExceptionBase &error)
      {
        throw std::invalid_argument(std::string("invalid tagged mesh: ") + error.what());
      }

    // Keep the existing native owner and notify its DoF handlers after validation.
    triangulation.copy_triangulation(staged);
    ++mesh_generation;
  }
}
