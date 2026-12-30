#include "native_types.h"

#include <deal.II/grid/grid_in.h>

#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/xml_parser.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <locale>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py_dealii
{
  namespace
  {
    constexpr int vtk_line = 3;
    constexpr int vtk_triangle = 5;
    constexpr int vtk_quad = 9;

    using Vertex = std::array<double, 2>;
    using Edge = std::pair<int, int>;

    struct Record
    {
      int size;
      std::array<int, 4> vertices{};
    };

    void
    expect(std::istream &input, const std::string &keyword)
    {
      std::string actual;
      if (!(input >> actual) || actual != keyword)
        throw std::invalid_argument("expected VTK " + keyword);
    }

    int
    count(std::istream &input, const std::string &array)
    {
      int value;
      if (!(input >> value) || value <= 0)
        throw std::invalid_argument("invalid VTK " + array + " count");
      return value;
    }

    bool
    read_vtk_header(std::istream &input)
    {
      std::string version, title, mode, dataset;
      if (!std::getline(input, version) || !std::getline(input, title) ||
          !std::getline(input, mode) || !std::getline(input, dataset))
        throw std::invalid_argument("incomplete legacy VTK header");
      if (mode != "ASCII")
        throw std::invalid_argument("legacy VTK input must be ASCII (BINARY is unsupported)");
      if (dataset != "DATASET UNSTRUCTURED_GRID")
        throw std::invalid_argument("legacy VTK input must use DATASET UNSTRUCTURED_GRID");
      if (version != "# vtk DataFile Version 3.0" &&
          version != "# vtk DataFile Version 5.1")
        throw std::invalid_argument("legacy VTK input must use version 3.0 or 5.1");
      return version.back() == '1';
    }

    std::vector<Vertex>
    read_vertices(std::istream &input)
    {
      expect(input, "POINTS");
      const auto n_points = count(input, "POINTS");
      std::string type;
      if (!(input >> type) || (type != "float" && type != "double"))
        throw std::invalid_argument("VTK POINTS must use float or double coordinates");

      std::vector<Vertex> vertices;
      for (int i = 0; i < n_points; ++i)
        {
          double x, y, z;
          if (!(input >> x >> y >> z) ||
              !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
            throw std::invalid_argument("invalid VTK POINTS coordinate");
          if (z != 0.)
            throw std::invalid_argument("VTK POINTS must lie in the xy plane");
          vertices.push_back({x, y});
        }
      return vertices;
    }

    std::vector<int>
    read_offsets(std::istream &input, const int n_offsets, const int payload_size)
    {
      expect(input, "OFFSETS");
      std::string type;
      if (!(input >> type) || (type != "vtktypeint32" && type != "vtktypeint64"))
        throw std::invalid_argument("invalid VTK OFFSETS type");
      int previous;
      if (!(input >> previous) || previous != 0)
        throw std::invalid_argument("VTK OFFSETS must start at zero");
      std::vector<int> sizes;
      for (int i = 1; i < n_offsets; ++i)
        {
          int offset;
          if (!(input >> offset) || offset < previous || offset > payload_size ||
              offset - previous < 2 || offset - previous > 4)
            throw std::invalid_argument("invalid VTK OFFSETS array");
          sizes.push_back(offset - previous);
          previous = offset;
        }
      if (previous != payload_size)
        throw std::invalid_argument("VTK OFFSETS do not match the CONNECTIVITY size");
      expect(input, "CONNECTIVITY");
      if (!(input >> type) || (type != "vtktypeint32" && type != "vtktypeint64"))
        throw std::invalid_argument("invalid VTK CONNECTIVITY type");
      return sizes;
    }

    std::vector<Record>
    read_records(std::istream &input, const bool uses_offsets, const int n_vertices)
    {
      expect(input, "CELLS");
      const auto n_entries = count(input, "CELLS");
      const auto payload_size = count(input, "CELLS connectivity");
      const auto sizes = uses_offsets ? read_offsets(input, n_entries, payload_size) :
                                        std::vector<int>{};
      const auto n_records = uses_offsets ? n_entries - 1 : n_entries;

      std::vector<Record> records;
      long long entries_read = 0;
      for (int i = 0; i < n_records; ++i)
        {
          int size;
          if (uses_offsets)
            size = sizes[i];
          else if (!(input >> size) || size < 2 || size > 4)
            throw std::invalid_argument("invalid VTK CELLS record size");

          Record record{size};
          auto end = record.vertices.begin() + size;
          for (auto vertex = record.vertices.begin(); vertex != end; ++vertex)
            if (!(input >> *vertex) || *vertex < 0 || *vertex >= n_vertices)
              throw std::invalid_argument("invalid VTK cell vertex reference");
          auto sorted = record.vertices;
          std::sort(sorted.begin(), sorted.begin() + size);
          if (std::adjacent_find(sorted.begin(), sorted.begin() + size) != sorted.begin() + size)
            throw std::invalid_argument("repeated vertex in VTK cell");
          records.push_back(record);
          entries_read += size + (uses_offsets ? 0 : 1);
        }
      if (entries_read != payload_size)
        throw std::invalid_argument("VTK CELLS connectivity size mismatch");
      return records;
    }

    Edge
    edge_key(const Record &record, const int i)
    {
      return std::minmax(record.vertices[i], record.vertices[(i + 1) % record.size]);
    }

    void
    validate_cell_geometry(const Record &record, const std::vector<Vertex> &vertices)
    {
      double first_turn = 0.;
      for (int i = 0; i < record.size; ++i)
        {
          const auto &a = vertices[record.vertices[i]];
          const auto &b = vertices[record.vertices[(i + 1) % record.size]];
          const auto &c = vertices[record.vertices[(i + 2) % record.size]];
          const auto turn = (b[0] - a[0]) * (c[1] - b[1]) -
                            (b[1] - a[1]) * (c[0] - b[0]);
          if (!std::isfinite(turn) || turn == 0. || (i != 0 && (turn > 0) != (first_turn > 0)))
            throw std::invalid_argument("VTK cells must be nondegenerate and convex in VTK vertex order");
          first_turn = turn;
        }
    }

    enum class RecordKind { cell, boundary_line, interior_line };

    std::vector<RecordKind>
    read_types(std::istream &input, const std::vector<Vertex> &vertices,
               const std::vector<Record> &records)
    {
      expect(input, "CELL_TYPES");
      if (count(input, "CELL_TYPES") != static_cast<int>(records.size()))
        throw std::invalid_argument("VTK CELL_TYPES count does not match CELLS");

      std::map<Edge, int> edge_use;
      std::set<Edge> lines;
      std::set<std::array<int, 4>> cells;
      std::vector<RecordKind> kinds;
      int cell_type = 0;
      for (const auto &record : records)
        {
          int type;
          if (!(input >> type))
            throw std::invalid_argument("invalid VTK CELL_TYPES array");

          if (type == vtk_line && record.size == 2)
            {
              const auto edge = edge_key(record, 0);
              const auto found = edge_use.find(edge);
              if (found == edge_use.end() || !lines.insert(edge).second)
                throw std::invalid_argument("VTK line must mark a unique cell edge after the cells");
              kinds.push_back(found->second == 1 ? RecordKind::boundary_line : RecordKind::interior_line);
              continue;
            }

          if ((type != vtk_triangle || record.size != 3) &&
              (type != vtk_quad || record.size != 4))
            throw std::invalid_argument("VTK requires linear triangles or quadrilaterals and lines");
          if (!lines.empty() || (cell_type != 0 && cell_type != type))
            throw std::invalid_argument("VTK requires one cell type, with all cells before tagged lines");
          cell_type = type;

          validate_cell_geometry(record, vertices);
          auto sorted = record.vertices;
          std::sort(sorted.begin(), sorted.begin() + record.size);
          if (!cells.insert(sorted).second)
            throw std::invalid_argument("duplicate VTK cell");
          for (int i = 0; i < record.size; ++i)
            if (++edge_use[edge_key(record, i)] > 2)
              throw std::invalid_argument("nonmanifold VTK edge");
          kinds.push_back(RecordKind::cell);
        }
      if (cells.empty())
        throw std::invalid_argument("VTK input must contain planar cells");
      return kinds;
    }

    void
    read_ids(std::istream &input, const std::vector<RecordKind> &kinds)
    {
      const bool has_interior_lines =
        std::find(kinds.begin(), kinds.end(), RecordKind::interior_line) != kinds.end();
      std::string keyword;
      if (!(input >> keyword) && input.eof())
        {
          if (has_interior_lines)
            throw std::invalid_argument("VTK interior lines require a MaterialID array");
          return;
        }
      if (keyword != "CELL_DATA" ||
          count(input, "CELL_DATA") != static_cast<int>(kinds.size()))
        throw std::invalid_argument("VTK CELL_DATA must match the number of CELLS records");

      bool material = false;
      bool manifold = false;
      while (input >> keyword)
        {
          std::string name, declaration;
          if (keyword != "SCALARS" || !(input >> name) ||
              !std::getline(input, declaration) ||
              (name != "MaterialID" && name != "ManifoldID"))
            throw std::invalid_argument("VTK CELL_DATA supports only MaterialID and ManifoldID SCALARS");

          bool &seen = name == "MaterialID" ? material : manifold;
          if (seen)
            throw std::invalid_argument("duplicate VTK " + name + " array");
          seen = true;

          std::istringstream scalar_type(declaration);
          std::string type, components, extra;
          if (!(scalar_type >> type) || type != "int" ||
              ((scalar_type >> components) && (components != "1" || scalar_type >> extra)))
            throw std::invalid_argument("VTK " + name + " must be a scalar int array");
          expect(input, "LOOKUP_TABLE");
          expect(input, "default");

          for (const auto kind : kinds)
            {
              int id;
              if (!(input >> id))
                throw std::invalid_argument("invalid VTK " + name + " array");
              if (name == "MaterialID" && (id == -1) != (kind == RecordKind::interior_line))
                throw std::invalid_argument("VTK MaterialID uses -1 only for interior lines");
            }
        }
      if ((!material && !manifold) ||
          (!material && has_interior_lines))
        throw std::invalid_argument("VTK CELL_DATA requires ID arrays and MaterialID for interior lines");
    }

    // GridIn relies on unchecked stream extractions for some arrays in release
    // mode. Validate the supported subset before giving it the same records.
    void
    validate_vtk(std::istream &input)
    {
      const auto uses_offsets = read_vtk_header(input);
      const auto vertices = read_vertices(input);
      const auto records = read_records(input, uses_offsets, static_cast<int>(vertices.size()));
      read_ids(input, read_types(input, vertices, records));
      input.clear();
      input.seekg(0);
    }

    void
    validate_vtu_archive(std::istream &input)
    {
      namespace pt = boost::property_tree;
      pt::ptree tree;
      pt::read_xml(input, tree);
      const auto section = tree.get_child_optional("VTKFile.dealiiData");
      if (!section)
        throw std::invalid_argument(
          "VTU has no embedded deal.II triangulation (dealiiData). "
          "Use GridOut.write_vtu(..., serialize_triangulation=True) to create a mesh archive.");
      const auto &payload = section->data();
      if (section->get<std::string>("<xmlattr>.encoding", "") != "base64" ||
          payload.size() < 5 || payload.back() != '\n')
        throw std::invalid_argument("invalid VTU dealiiData archive");

      // GridIn::read_vtu strips the final newline before decoding the archive.
      input.clear();
      input.seekg(0);
    }
  }

  template <>
  void
  TriangulationHandle<2, 2>::read_vtk(std::istream &input)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");

    input.imbue(std::locale::classic());
    validate_vtk(input);
    // The native distortion check uses quadrilateral connectivity. The
    // geometry validation above checks the vertices of each supported cell.
    Native staged;
    try
      {
        dealii::GridIn<2>(staged).read_vtk(input);
      }
    catch (const dealii::ExceptionBase &error)
      {
        throw std::invalid_argument(std::string("invalid VTK mesh: ") + error.what());
      }
    triangulation.copy_triangulation(staged);
    ++mesh_generation;
  }

  template <>
  void
  TriangulationHandle<2, 2>::read_vtu(std::istream &input)
  {
    if (triangulation.n_cells() != 0)
      throw std::invalid_argument("the triangulation must be empty");

    Native staged;
    try
      {
        validate_vtu_archive(input);
        dealii::GridIn<2>(staged).read_vtu(input);
      }
    catch (const std::invalid_argument &)
      {
        throw;
      }
    catch (const std::exception &error)
      {
        throw std::invalid_argument(std::string("invalid or incompatible VTU archive: ") + error.what());
      }
    if (staged.n_active_cells() == 0)
      throw std::invalid_argument("the VTU archive contains an empty triangulation");
    if (staged.get_reference_cells().size() != 1)
      throw std::invalid_argument("the VTU archive contains mixed reference cells");
    triangulation.copy_triangulation(staged);
    ++mesh_generation;
  }
}
