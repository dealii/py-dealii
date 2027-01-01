#ifndef PY_DEALII_INTERIOR_FACES_H
#define PY_DEALII_INTERIOR_FACES_H

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_interface_values.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py_dealii
{
  template <int dim, class Mesh = dealii::DoFHandler<dim>>
  struct InteriorFace
  {
    using Cell = typename Mesh::active_cell_iterator;
    static constexpr unsigned int whole_face = dealii::numbers::invalid_unsigned_int;

    struct Side
    {
      Cell cell;
      unsigned int face;
      unsigned int subface = whole_face;
    };

    Side plus;
    Side minus;
  };

  // Each conforming face has one visit, from the smaller active cell index.
  // A hanging face is visited from its fine cells, with the coarse side plus.
  // The iterator holds no Python state and can be shared by assembly.
  template <int dim, class Mesh = dealii::DoFHandler<dim>>
  class InteriorFaces
  {
    using Face = InteriorFace<dim, Mesh>;
    using Iterator = typename Face::Cell;

  public:
    explicit InteriorFaces(const Mesh &mesh)
      : cell(mesh.begin_active()), end(mesh.end())
    {}

    std::optional<Face>
    next()
    {
      for (; cell != end; ++cell, face = 0)
        while (face < cell->n_faces())
          {
            const auto f = face++;
            if (cell->at_boundary(f))
              continue;
            const auto neighbor = cell->neighbor(f);
            if (cell->neighbor_is_coarser(f))
              {
                const auto [coarse_face, subface] = cell->neighbor_of_coarser_neighbor(f);
                return Face{{Iterator(neighbor), coarse_face, subface}, {cell, f}};
              }
            if (neighbor->is_active() && cell->active_cell_index() < neighbor->active_cell_index())
              return Face{{cell, f}, {Iterator(neighbor), cell->neighbor_face_no(f)}};
          }
      return std::nullopt;
    }

  private:
    Iterator cell;
    Iterator end;
    unsigned int face = 0;
  };

  template <int dim, class Mesh>
  void
  validate_interior_face(const InteriorFace<dim, Mesh> &face)
  {
    using Side = typename InteriorFace<dim, Mesh>::Side;
    constexpr auto whole = InteriorFace<dim, Mesh>::whole_face;
    const auto validate_side = [](const Side &side) {
      if (side.face >= side.cell->n_faces())
        throw std::invalid_argument("local face index is out of range");
      if (side.cell->at_boundary(side.face))
        throw std::invalid_argument("an interior interface cannot use an exterior face");
      if (side.subface != whole && side.subface >= side.cell->face(side.face)->n_children())
        throw std::invalid_argument("subface index is out of range on the selected face");
    };

    validate_side(face.plus);
    validate_side(face.minus);
    const auto &plus = face.plus;
    const auto &minus = face.minus;
    const auto check_hanging = [whole](const Side &fine, const Side &coarse) {
      if (fine.subface != whole || fine.cell->neighbor(fine.face) != coarse.cell)
        return false;
      const auto [coarse_face, coarse_subface] = fine.cell->neighbor_of_coarser_neighbor(fine.face);
      return coarse.face == coarse_face && coarse.subface == coarse_subface;
    };

    bool matches;
    if (plus.cell->neighbor_is_coarser(plus.face))
      matches = check_hanging(plus, minus);
    else if (minus.cell->neighbor_is_coarser(minus.face))
      matches = check_hanging(minus, plus);
    else
      matches = plus.subface == whole && minus.subface == whole &&
                plus.cell->neighbor(plus.face) == minus.cell &&
                plus.cell->neighbor_face_no(plus.face) == minus.face;
    if (!matches)
      throw std::invalid_argument("the cells, faces and subfaces do not identify the same interface");
  }

  template <int dim, class Mesh>
  void
  reinit_interface(dealii::FEInterfaceValues<dim> &values, const InteriorFace<dim, Mesh> &face)
  {
    values.reinit(face.plus.cell, face.plus.face, face.plus.subface,
                  face.minus.cell, face.minus.face, face.minus.subface);
  }

  // Both traces and all local blocks use the plus side's physical point order.
  // Matching explicitly also covers different local reference-face orientations.
  template <int dim, class Mesh>
  std::vector<unsigned int>
  align_interface_points(const dealii::FEInterfaceValues<dim> &values,
                         const InteriorFace<dim, Mesh> &face)
  {
    const auto &plus = values.get_fe_face_values(0).get_quadrature_points();
    const auto &minus = values.get_fe_face_values(1).get_quadrature_points();
    if (plus.size() != minus.size())
      throw std::invalid_argument("the interface sides have different quadrature sizes");
    const double scale = std::max(face.plus.cell->diameter(), face.minus.cell->diameter());
    if (std::equal(plus.begin(), plus.end(), minus.begin()))
      {
        std::vector<unsigned int> permutation(plus.size());
        for (unsigned int q = 0; q < plus.size(); ++q)
          permutation[q] = q;
        return permutation;
      }

    std::vector<unsigned int> permutation;
    permutation.reserve(plus.size());
    std::vector<bool> matched(minus.size(), false);
    for (const auto &point : plus)
      {
        double coordinate_scale = scale;
        for (unsigned int axis = 0; axis < dim; ++axis)
          coordinate_scale = std::max(coordinate_scale, std::abs(point[axis]));
        const auto tolerance = 1e-10 * scale +
                               16. * std::numeric_limits<double>::epsilon() * coordinate_scale;
        unsigned int candidate = 0;
        for (; candidate < minus.size(); ++candidate)
          if (!matched[candidate] && point.distance(minus[candidate]) <= tolerance)
            break;
        if (candidate == minus.size())
          throw std::invalid_argument("the interface sides do not share physical quadrature points");
        matched[candidate] = true;
        permutation.push_back(candidate);
      }
    return permutation;
  }
} // namespace py_dealii

#endif
