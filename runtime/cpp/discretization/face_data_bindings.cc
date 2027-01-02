#include "data_out_cell_data.h"
#include "interior_faces.h"
#include "triangulation_cells.h"

#include <deal.II/distributed/tria_base.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <tuple>

namespace py_dealii
{
  namespace nb = nanobind;

  using Segment = std::array<std::array<double, 2>, 2>;

  class FaceDataLayout
  {
    using Face = InteriorFace<2, NativeTriangulation>;
    using Incidence = std::tuple<std::string, unsigned int, std::optional<unsigned int>, int>;
    using Piece = std::tuple<TriangulationFace, std::vector<Incidence>>;

  public:
    explicit FaceDataLayout(std::shared_ptr<Mesh> triangulation)
      : owner(std::move(triangulation)), generation(owner->generation())
    {
      if (dynamic_cast<const dealii::parallel::TriangulationBase<2> *>(&owner->native()))
        throw std::invalid_argument("FaceData requires a serial planar triangulation");
    }

    void validate() const
    {
      check_triangulation_generation(*owner, generation);
    }

    std::vector<Piece> records(const bool include_boundary) const
    {
      validate();
      std::vector<Piece> pieces;
      const auto &mesh = owner->native();
      InteriorFaces<2, NativeTriangulation> interior(mesh);
      while (const auto face = interior.next())
        {
          const auto &whole = face->plus.subface == Face::whole_face ? face->plus : face->minus;
          pieces.emplace_back(make_face(whole),
                              std::vector{incidence(face->plus), incidence(face->minus)});
        }

      if (include_boundary)
        for (const auto &cell : mesh.active_cell_iterators())
          for (const auto local_face : cell->face_indices())
            if (cell->at_boundary(local_face))
              {
                const Face::Side side{cell, local_face};
                pieces.emplace_back(make_face(side), std::vector{incidence(side)});
              }
      return pieces;
    }

    std::string cell_id(const TriangulationCell &cell, const std::int64_t local_face) const
    {
      validate();
      if (cell.triangulation() != owner)
        throw std::invalid_argument("the cell belongs to a different triangulation");
      const auto &native = cell.native();
      if (!native->is_active())
        throw std::invalid_argument("FaceData requires an active cell");
      if (local_face < 0 || local_face >= native->n_faces())
        throw std::invalid_argument("local face index is out of range");
      return cell.id();
    }

    int face_index(const TriangulationFace &face) const
    {
      validate();
      if (face.owner != owner)
        throw std::invalid_argument("the face belongs to a different triangulation");
      return face.native()->index();
    }

    double length(const TriangulationFace &face) const
    {
      face_index(face);
      return face.native()->measure();
    }

    Segment vertices(const TriangulationFace &face) const
    {
      face_index(face);
      const auto &native = face.native();
      const auto &first = native->vertex(0);
      const auto &last = native->vertex(1);
      return {{{first[0], first[1]}, {last[0], last[1]}}};
    }

  private:
    TriangulationFace make_face(const Face::Side &side) const
    {
      return {owner, side.cell->face(side.face), generation};
    }

    static Incidence incidence(const Face::Side &side)
    {
      const auto subface = side.subface == Face::whole_face ? std::nullopt :
                                                            std::optional(side.subface);
      return {side.cell->id().to_string(), side.face, subface, side.cell->face(side.face)->index()};
    }

    std::shared_ptr<Mesh> owner;
    std::uint64_t generation;
  };

  void
  write_face_vtu(const std::filesystem::path &path,
                 const std::vector<Segment> &segments,
                 const detail::VtkCellData &fields,
                 const detail::VtkComponentCellData &components,
                 const detail::VtkStringCellData &strings)
  {
    using namespace dealii::DataOutBase;
    std::vector<Patch<1, 2>> patches(segments.size());
    for (std::size_t row = 0; row < segments.size(); ++row)
      {
        auto &patch = patches[row];
        patch.reference_cell = dealii::ReferenceCells::Line;
        patch.data.reinit(0, 2);
        for (unsigned int point = 0; point < 2; ++point)
          patch.vertices[point] = dealii::Point<2>(segments[row][point][0], segments[row][point][1]);
        patch.patch_index = row;
      }

    std::ofstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.imbue(std::locale::classic());
    output.precision(std::numeric_limits<double>::max_digits10);
    output.open(path, std::ios::binary);
    VtkFlags flags;
    flags.print_date_and_time = false;
    if (patches.empty())
      {
        write_vtu_header(output, flags);
        output << "<Piece NumberOfPoints=\"0\" NumberOfCells=\"0\">\n"
               << "<Points><DataArray type=\"Float64\" NumberOfComponents=\"3\"/></Points>\n"
               << "<Cells><DataArray type=\"Int64\" Name=\"connectivity\"/>"
               << "<DataArray type=\"Int64\" Name=\"offsets\"/>"
               << "<DataArray type=\"UInt8\" Name=\"types\"/></Cells>\n"
               << " </Piece>\n";
        write_vtu_footer(output);
      }
    else
      write_vtu(patches, {}, {}, flags, output);
    output.close();
    detail::append_vtu_cell_data(path, fields, components, strings);
  }

  void
  register_face_data(nb::module_ &module)
  {
    nb::class_<FaceDataLayout>(module, "_FaceDataLayout")
      .def(nb::init<std::shared_ptr<Mesh>>())
      .def("validate", &FaceDataLayout::validate)
      .def("records", &FaceDataLayout::records)
      .def("cell_id", &FaceDataLayout::cell_id)
      .def("face_index", &FaceDataLayout::face_index)
      .def("length", &FaceDataLayout::length)
      .def("vertices", &FaceDataLayout::vertices);
    module.def("_write_face_vtu", &write_face_vtu);
  }
} // namespace py_dealii
