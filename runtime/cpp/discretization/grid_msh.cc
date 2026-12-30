#include "grid_msh.h"
#include "native_types.h"

#include <deal.II/grid/grid_in.h>
#include <deal.II/grid/grid_out.h>

#include <nanobind/stl/filesystem.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using Edge = std::pair<int, int>;
    using Point = std::array<double, 2>;

    enum class MshVersion
    {
      legacy,
      v22,
      v41
    };

    template <typename T>
    T
    read(std::istream &input, const char *description)
    {
      T value;
      if (!(input >> value))
        throw std::invalid_argument(std::string("invalid or missing ") + description);
      return value;
    }

    int
    count(std::istream &input, const char *description)
    {
      const auto value = read<int>(input, description);
      if (value < 0)
        throw std::invalid_argument(std::string("negative ") + description);
      return value;
    }

    int
    identifier(std::istream &input, const char *description)
    {
      const auto value = read<int>(input, description);
      if (value <= 0)
        throw std::invalid_argument(std::string("nonpositive ") + description);
      return value;
    }

    double
    coordinate(std::istream &input)
    {
      const auto value = read<double>(input, "MSH coordinate");
      if (!std::isfinite(value))
        throw std::invalid_argument("MSH coordinates must be finite");
      return value;
    }

    void
    expect(std::istream &input, const char *marker)
    {
      if (std::string value; !(input >> value) || value != marker)
        throw std::invalid_argument(std::string("expected ") + marker);
    }

    MshVersion
    read_header(std::istream &input)
    {
      const auto marker = read<std::string>(input, "MSH header");
      if (marker == "$NOD")
        return MshVersion::legacy;
      if (marker != "$MeshFormat")
        throw std::invalid_argument("expected a Gmsh $MeshFormat or legacy $NOD header");

      const auto version = read<std::string>(input, "MSH version");
      if (read<int>(input, "MSH file type") != 0)
        throw std::invalid_argument("binary MSH is unsupported; export ASCII 2.2 or 4.1");
      if (version != "2.2" && version != "4.1")
        throw std::invalid_argument("unsupported MSH version; export ASCII 2.2 or 4.1");
      if (read<int>(input, "MSH data size") != sizeof(double))
        throw std::invalid_argument("unsupported MSH data size");
      expect(input, "$EndMeshFormat");
      return version == "2.2" ? MshVersion::v22 : MshVersion::v41;
    }

    // Display names have no effect on numeric IDs. Remove them and comments
    // before native parsing so a word in a label cannot act as a section marker.
    std::string
    strip_annotations(std::istream &input)
    {
      std::string mesh;
      std::string end_marker;
      for (std::string line; std::getline(input, line);)
        {
          if (!line.empty() && line.back() == '\r')
            line.pop_back();
          if (!end_marker.empty())
            {
              if (line == end_marker)
                end_marker.clear();
            }
          else if (line == "$PhysicalNames" || line == "$Comments")
            end_marker = "$End" + line.substr(1);
          else
            {
              mesh += line;
              mesh += '\n';
            }
        }
      if (!end_marker.empty())
        throw std::invalid_argument("missing MSH section marker " + end_marker);
      return mesh;
    }

    using Entities = std::array<std::map<int, int>, 3>;

    // 4.1 stores physical groups on geometric entities, rather than elements.
    Entities
    read_entities(std::istream &input)
    {
      std::array<int, 3> sizes;
      for (auto &size : sizes)
        size = count(input, "MSH entity count");
      if (count(input, "MSH volume entity count") != 0)
        throw std::invalid_argument("MSH volume entities are unsupported in a 2D mesh");

      Entities entities;
      for (unsigned int dim = 0; dim < entities.size(); ++dim)
        for (int i = 0; i < sizes[dim]; ++i)
          {
            const auto entity = identifier(input, "MSH entity tag");
            for (int axis = 0; axis < (dim == 0 ? 3 : 6); ++axis)
              coordinate(input);
            const auto groups = count(input, "MSH physical group count");
            if (groups > 1)
              throw std::invalid_argument("ambiguous MSH entity with multiple physical groups");
            const auto physical = groups == 1 ? identifier(input, "MSH physical tag") : 0;
            if (!entities[dim].emplace(entity, physical).second)
              throw std::invalid_argument("duplicate MSH entity tag");
            if (dim != 0)
              {
                const auto bounds = count(input, "MSH bounding entity count");
                for (int j = 0; j < bounds; ++j)
                  read<int>(input, "MSH oriented bounding entity tag");
              }
          }
      expect(input, "$EndEntities");
      return entities;
    }

    struct BlockHeader
    {
      int blocks;
      int records;
      int min_tag;
      int max_tag;
    };

    BlockHeader
    read_block_header(std::istream &input, const MshVersion version)
    {
      if (version != MshVersion::v41)
        return {1, count(input, "MSH record count"), 1, std::numeric_limits<int>::max()};
      return {count(input, "MSH block count"),
              count(input, "MSH record count"),
              count(input, "MSH minimum tag"),
              count(input, "MSH maximum tag")};
    }

    template <typename Records>
    void
    check_block_counts(const BlockHeader &header,
                       const Records &records,
                       const MshVersion version)
    {
      if (records.size() != static_cast<std::size_t>(header.records) ||
          (version == MshVersion::v41 && !records.empty() &&
           (records.begin()->first != header.min_tag ||
            records.rbegin()->first != header.max_tag)))
        throw std::invalid_argument("MSH record count or tag range does not match the header");
    }

    int
    read_entity_dimension(std::istream &input, const Entities *entities, int &entity)
    {
      const auto dim = count(input, "MSH block dimension");
      entity = identifier(input, "MSH block entity tag");
      if (dim > 2 || (entities && (*entities)[dim].count(entity) == 0))
        throw std::invalid_argument("unknown or unsupported MSH block entity");
      return dim;
    }

    Point
    read_node(std::istream &input)
    {
      const Point point{coordinate(input), coordinate(input)};
      if (coordinate(input) != 0.0)
        throw std::invalid_argument("MSH nodes must lie in the xy plane");
      return point;
    }

    std::map<int, Point>
    read_nodes(std::istream &input, const MshVersion version, const Entities *entities)
    {
      const auto header = read_block_header(input, version);
      std::map<int, Point> nodes;
      const auto add_node = [&](const int tag) {
        if (!nodes.emplace(tag, read_node(input)).second)
          throw std::invalid_argument("duplicate MSH node tag");
      };
      for (int block = 0; block < header.blocks; ++block)
        if (version == MshVersion::v41)
          {
            int entity;
            read_entity_dimension(input, entities, entity);
            if (count(input, "MSH parametric node flag") != 0)
              throw std::invalid_argument("parametric MSH node blocks are unsupported");
            const auto size = count(input, "MSH node block size");
            std::vector<int> tags;
            for (int i = 0; i < size; ++i)
              tags.push_back(identifier(input, "MSH node tag"));
            for (const auto tag : tags)
              add_node(tag);
          }
        else
          for (int i = 0; i < header.records; ++i)
            add_node(identifier(input, "MSH node tag"));

      check_block_counts(header, nodes, version);
      expect(input, version == MshVersion::legacy ? "$ENDNOD" : "$EndNodes");
      return nodes;
    }

    int
    element_dimension(const int type)
    {
      switch (type)
        {
          case 15: return 0;
          case 1: return 1;
          case 2:
          case 3: return 2;
          default:
            throw std::invalid_argument("unsupported MSH element type " + std::to_string(type) +
                                        "; use linear triangles or quadrilaterals");
        }
    }

    long long
    read_v22_physical_tag(std::istream &record)
    {
      const auto tags = count(record, "MSH element tag count");
      const auto physical = tags > 0 ? read<long long>(record, "MSH physical tag") : 0;
      if (tags > 1)
        read<int>(record, "MSH geometric entity tag");
      if (tags > 3 || (tags == 3 && count(record, "MSH partition count") != 0))
        throw std::invalid_argument("partitioned MSH elements are unsupported");
      return physical;
    }

    struct MeshRecords
    {
      const std::map<int, Point> &nodes;
      std::map<int, int> elements;
      std::set<std::vector<int>> cells;
      std::map<Edge, unsigned int> edge_use;
      std::set<Edge> boundary_edges;
      int cell_type = 0;

      void
      add(std::istream &record,
          MshVersion version,
          int type,
          int dim,
          long long physical)
      {
        const auto id = identifier(record, "MSH element tag");
        if (version != MshVersion::v41)
          {
            type = read<int>(record, "MSH element type");
            dim = element_dimension(type);
            if (version == MshVersion::v22)
              physical = read_v22_physical_tag(record);
            else
              {
                physical = read<long long>(record, "MSH physical tag");
                read<unsigned int>(record, "MSH elementary region");
              }
          }

        const int vertices_per_element = type == 15 ? 1 : type + 1;
        if (version == MshVersion::legacy &&
            count(record, "legacy MSH element node count") != vertices_per_element)
          throw std::invalid_argument("incorrect MSH element node count");
        if (!elements.emplace(id, type).second)
          throw std::invalid_argument("duplicate MSH element tag");
        if ((dim == 0 && physical != 0) || physical < 0 ||
            (dim == 1 && physical >= dealii::numbers::internal_face_boundary_id) ||
            (dim == 2 && physical >= dealii::numbers::invalid_material_id))
          throw std::invalid_argument(dim == 0 ? "MSH physical groups on points are unsupported" :
                                                  "MSH physical tag is out of range");

        std::vector<int> vertices;
        for (int i = 0; i < vertices_per_element; ++i)
          {
            const auto node = identifier(record, "MSH element node reference");
            if (nodes.count(node) == 0)
              throw std::invalid_argument("MSH element references an unknown node");
            vertices.push_back(node);
          }
        if (record >> std::ws && !record.eof())
          throw std::invalid_argument("unexpected data at end of MSH element record");
        auto sorted = vertices;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
          throw std::invalid_argument("repeated node in MSH element");
        if (dim == 1 && !boundary_edges.emplace(sorted[0], sorted[1]).second)
          throw std::invalid_argument("duplicate MSH line; check for multiple physical groups");
        if (dim == 2)
          add_cell(type, vertices, sorted);
      }

      void
      add_cell(const int type,
               const std::vector<int> &vertices,
               const std::vector<int> &sorted)
      {
        if (cell_type != 0 && type != cell_type)
          throw std::invalid_argument("mixed triangles and quadrilaterals are unsupported");
        cell_type = type;
        if (!cells.insert(sorted).second)
          throw std::invalid_argument("duplicate MSH cell; check for multiple physical groups");

        double first_turn = 0.0;
        for (std::size_t i = 0; i < vertices.size(); ++i)
          {
            const auto a = vertices[i];
            const auto b = vertices[(i + 1) % vertices.size()];
            const auto c = vertices[(i + 2) % vertices.size()];
            const auto &p = nodes.at(a);
            const auto &q = nodes.at(b);
            const auto &r = nodes.at(c);
            const auto turn = (q[0] - p[0]) * (r[1] - q[1]) -
                              (q[1] - p[1]) * (r[0] - q[0]);
            if (i == 0)
              first_turn = turn;
            if (!std::isfinite(turn) || turn == 0.0 || (turn > 0) != (first_turn > 0))
              throw std::invalid_argument("degenerate or non-convex MSH cell");

            if (++edge_use[std::minmax(a, b)] > 2)
              throw std::invalid_argument("nonmanifold MSH edge");
          }
      }
    };

    int
    read_elements(std::istream &input,
                  const MshVersion version,
                  const Entities *entities,
                  const std::map<int, Point> &nodes)
    {
      const auto header = read_block_header(input, version);
      MeshRecords mesh{nodes, {}, {}, {}, {}, 0};
      for (int block = 0; block < header.blocks; ++block)
        {
          int type = 0;
          int dim = 0;
          int physical = 0;
          int size = header.records;
          if (version == MshVersion::v41)
            {
              int entity;
              dim = read_entity_dimension(input, entities, entity);
              type = read<int>(input, "MSH element type");
              size = count(input, "MSH element block size");
              if (dim != element_dimension(type))
                throw std::invalid_argument("MSH element type does not match its block dimension");
              if (entities)
                physical = (*entities)[dim].at(entity);
            }
          // Element records in all supported versions occupy individual lines.
          for (int i = 0; i < size; ++i)
            {
              std::string line;
              if (!std::getline(input >> std::ws, line))
                throw std::invalid_argument("missing MSH element record");
              std::istringstream record(line);
              record.imbue(std::locale::classic());
              mesh.add(record, version, type, dim, physical);
            }
        }

      check_block_counts(header, mesh.elements, version);
      if (mesh.cell_type == 0)
        throw std::invalid_argument("MSH mesh must contain 2D cells");
      for (const auto &edge : mesh.boundary_edges)
        if (const auto found = mesh.edge_use.find(edge);
            found == mesh.edge_use.end() || found->second != 1)
          throw std::invalid_argument("MSH line must mark an exterior mesh edge");

      expect(input, version == MshVersion::legacy ? "$ENDELM" : "$EndElements");
      if (input >> std::ws && !input.eof())
        throw std::invalid_argument("unsupported data after the MSH elements section");
      return mesh.cell_type;
    }

    int
    validate_msh(std::istream &input)
    {
      const auto version = read_header(input);
      Entities entities;
      const Entities *entity_table = nullptr;
      if (version != MshVersion::legacy)
        {
          auto marker = read<std::string>(input, "MSH nodes section");
          if (version == MshVersion::v41 && marker == "$Entities")
            {
              entities = read_entities(input);
              entity_table = &entities;
              marker = read<std::string>(input, "MSH nodes section");
            }
          if (marker == "$PartitionedEntities")
            throw std::invalid_argument("partitioned MSH is unsupported");
          if (marker != "$Nodes")
            throw std::invalid_argument("expected $Nodes, found " + marker);
        }
      const auto nodes = read_nodes(input, version, entity_table);
      expect(input, version == MshVersion::legacy ? "$ELM" : "$Elements");
      return read_elements(input, version, entity_table, nodes);
    }

    void
    write_msh(const Mesh &mesh, const std::filesystem::path &path)
    {
      // The native legacy writer supports both simplex and hypercube cells.
      // A hanging interface cannot be represented by its active connectivity.
      mesh.native_reference_cell();
      if (mesh.native().has_hanging_nodes())
        throw std::invalid_argument("MSH export requires a conforming mesh without hanging nodes");

      std::ofstream out(path);
      if (!out)
        throw std::runtime_error("could not open MSH output file: " + path.string());

      out.exceptions(std::ios::badbit | std::ios::failbit);
      try
        {
          out.imbue(std::locale::classic());
          out.precision(std::numeric_limits<double>::max_digits10);
          dealii::GridOut writer;
          writer.set_flags(dealii::GridOutFlags::Msh(/*write_faces=*/true));
          writer.write_msh(mesh.native(), out);
          out.close();
        }
      catch (const std::ios_base::failure &error)
        {
          throw std::runtime_error("could not write MSH output file: " + path.string() +
                                   ": " + error.what());
        }
    }
  }

  template <>
  void
  TriangulationHandle<2, 2>::read_msh(std::istream &input)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");

    // Diagnose binary input before inspecting the rest as text.
    read_header(input);
    input.seekg(0);
    std::istringstream stream(strip_annotations(input));
    stream.imbue(std::locale::classic());
    const int cell_type = validate_msh(stream);
    stream.clear();
    stream.seekg(0);

    // deal.II 9.8's distortion check assumes hypercube vertex numbering.
    // Preflight has already checked the signed area of every triangle.
    dealii::Triangulation<2> staged(dealii::Triangulation<2>::none,
                                    /*check_for_distorted_cells=*/cell_type == 3);
    dealii::GridIn<2> reader(staged);
    try
      {
        reader.read_msh(stream);
      }
    catch (const dealii::ExceptionBase &error)
      {
        throw std::invalid_argument(std::string("invalid MSH mesh: ") + error.what());
      }
    triangulation.copy_triangulation(staged);
    ++mesh_generation;
  }

  void
  register_grid_msh(nb::module_ &module)
  {
    module.def("_read_msh", [](Mesh &mesh, const nb::bytes &data) {
      std::istringstream input(std::string(data.c_str(), data.size()));
      input.imbue(std::locale::classic());
      mesh.read_msh(input);
    });
    module.def("_write_msh", &write_msh, nb::arg("tria"), nb::arg("path"));
  }
}
