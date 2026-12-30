#include "grid_in.h"
#include "native_types.h"

#include <deal.II/grid/grid_in.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace py_dealii
{
  namespace
  {
    using Edge = std::pair<int, int>;

    // Some of deal.II's checks are debug-only, and its UCD reader ignores
    // out-of-plane coordinates and data fields. Validate the supported
    // records before passing the same stream to the native mesh reader.
    void
    validate_ucd(std::istream &input)
    {
      while (input >> std::ws && input.peek() == '#')
        {
          std::string comment;
          std::getline(input, comment);
        }
      const auto header = input.tellg();

      int n_vertices, n_records, node_data, cell_data, model_data;
      if (!(input >> n_vertices >> n_records >> node_data >> cell_data >> model_data) ||
          n_vertices <= 0 || n_records <= 0)
        throw std::invalid_argument("invalid UCD header");
      if (node_data != 0 || cell_data != 0 || model_data != 0)
        throw std::invalid_argument("UCD node, cell and model data are unsupported");

      std::set<int> vertices;
      for (int i = 0; i < n_vertices; ++i)
        {
          int id;
          double x, y, z;
          if (!(input >> id >> x >> y >> z) || id < 0 ||
              !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            throw std::invalid_argument("invalid UCD vertex record");
          if (z != 0.0)
            throw std::invalid_argument("UCD vertices must lie in the xy plane");
          if (!vertices.insert(id).second)
            throw std::invalid_argument("duplicate UCD vertex ID");
        }

      std::set<int> element_ids;
      std::set<std::array<int, 4>> quads;
      std::map<Edge, unsigned int> edge_use;
      std::set<Edge> boundary_edges;
      for (int i = 0; i < n_records; ++i)
        {
          int id;
          long long tag;
          std::string type;
          if (!(input >> id >> tag >> type) || id < 0 ||
              !element_ids.insert(id).second)
            throw std::invalid_argument("invalid or duplicate UCD element ID");
          if (type != "quad" && type != "line")
            throw std::invalid_argument("unsupported UCD element type: " + type);
          const bool is_quad = type == "quad";
          const auto tag_limit = is_quad ? dealii::numbers::invalid_material_id :
                                          dealii::numbers::internal_face_boundary_id;
          if (tag < 0 || tag >= tag_limit)
            throw std::invalid_argument("UCD material or boundary ID is out of range");

          std::array<int, 4> cell{};
          const auto count = is_quad ? cell.size() : 2;
          for (std::size_t j = 0; j < count; ++j)
            if (!(input >> cell[j]) || vertices.find(cell[j]) == vertices.end())
              throw std::invalid_argument("invalid UCD element vertex reference");

          auto sorted = cell;
          const auto end = sorted.begin() + count;
          std::sort(sorted.begin(), end);
          if (std::adjacent_find(sorted.begin(), end) != end)
            throw std::invalid_argument("repeated vertex in UCD element");

          if (is_quad)
            {
              if (!quads.insert(sorted).second)
                throw std::invalid_argument("duplicate UCD quadrilateral");
              for (std::size_t j = 0; j < count; ++j)
                {
                  const auto edge = std::minmax(cell[j], cell[(j + 1) % count]);
                  if (++edge_use[edge] > 2)
                    throw std::invalid_argument("nonmanifold UCD edge");
                }
            }
          else if (!boundary_edges.emplace(sorted[0], sorted[1]).second)
            throw std::invalid_argument("duplicate UCD boundary edge");
        }

      if (quads.empty())
        throw std::invalid_argument("UCD input must contain quadrilaterals");
      for (const auto &edge : boundary_edges)
        if (const auto found = edge_use.find(edge);
            found == edge_use.end() || found->second != 1)
          throw std::invalid_argument("UCD line must mark a boundary edge");
      if (input >> std::ws && !input.eof())
        throw std::invalid_argument("unexpected data after UCD element records");

      input.clear();
      input.seekg(header);
    }
  }

  template <>
  void
  TriangulationHandle<2, 2>::read_ucd(std::istream &input)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");

    validate_ucd(input);
    dealii::Triangulation<2> staged(dealii::Triangulation<2>::none, true);
    dealii::GridIn<2> reader(staged);
    try
      {
        reader.read_ucd(input, /*apply_all_indicators_to_manifolds=*/false);
      }
    catch (const dealii::ExceptionBase &error)
      {
        throw std::invalid_argument(std::string("invalid UCD mesh: ") + error.what());
      }

    // Keep the destination's identity and notify its existing subscribers.
    triangulation.copy_triangulation(staged);
    ++mesh_generation;
  }

  void
  register_grid_in(nanobind::module_ &module)
  {
    module.def("_read_vtk", [](Mesh &mesh, const nanobind::bytes &data) {
      std::istringstream input(std::string(data.c_str(), data.size()));
      mesh.read_vtk(input);
    });
    module.def("_read_vtu", [](Mesh &mesh, const nanobind::bytes &data) {
      std::istringstream input(std::string(data.c_str(), data.size()));
      mesh.read_vtu(input);
    });
    module.def("_read_ucd", [](Mesh &mesh, const nanobind::bytes &data) {
      std::istringstream input(std::string(data.c_str(), data.size()));
      mesh.read_ucd(input);
    });
  }
}
