#include "interior_faces.h"
#include "triangulation_cells.h"

#include <deal.II/distributed/tria_base.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <tuple>

namespace py_dealii
{
  namespace nb = nanobind;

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
  register_face_data(nb::module_ &module)
  {
    nb::class_<FaceDataLayout>(module, "_FaceDataLayout")
      .def(nb::init<std::shared_ptr<Mesh>>())
      .def("validate", &FaceDataLayout::validate)
      .def("records", &FaceDataLayout::records)
      .def("cell_id", &FaceDataLayout::cell_id)
      .def("face_index", &FaceDataLayout::face_index)
      .def("length", &FaceDataLayout::length);
  }
} // namespace py_dealii
