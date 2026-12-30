#include "tagged_connectivity.h"
#include "native_types.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <stdexcept>
#include <string>
#include <type_traits>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    template <typename Number, int rank>
    using Array = nb::ndarray<nb::numpy, const Number, nb::ndim<rank>, nb::c_contig, nb::device::cpu>;

    template <typename Buffer>
    auto
    flat_view(const Buffer &buffer)
    {
      using Element = std::remove_pointer_t<decltype(buffer.data())>;
      return dealii::ArrayView<Element>(buffer.data(), buffer.size());
    }

    TaggedConnectivity::CellKind
    cell_kind(const std::string &kind)
    {
      if (kind == "triangle")
        return TaggedConnectivity::CellKind::triangle;
      if (kind == "quadrilateral")
        return TaggedConnectivity::CellKind::quadrilateral;
      throw std::invalid_argument("cell_kind must be 'triangle' or 'quadrilateral'");
    }

    void
    create_tagged_mesh(Mesh &mesh, const Array<double, 2> &points, const std::string &kind,
                       const Array<std::int64_t, 2> &cells,
                       const Array<std::int64_t, 1> &material_ids,
                       const Array<std::int64_t, 2> &boundaries,
                       const Array<std::int64_t, 1> &boundary_ids,
                       const Array<std::int64_t, 1> &cell_manifold_ids,
                       const Array<std::int64_t, 1> &boundary_manifold_ids,
                       const bool allow_interior_lines)
    {
      const TaggedConnectivity data{cell_kind(kind), flat_view(points), flat_view(cells),
                                    flat_view(material_ids), flat_view(boundaries),
                                    flat_view(boundary_ids), flat_view(cell_manifold_ids),
                                    flat_view(boundary_manifold_ids), allow_interior_lines};
      if (points.shape(1) != 2 || cells.shape(1) != data.vertices_per_cell() ||
          boundaries.shape(1) != 2)
        throw std::invalid_argument("invalid tagged connectivity array shape");
      mesh.create_from_tagged_connectivity(data);
    }
  }

  void
  register_tagged_connectivity(nb::module_ &module)
  {
    module.def("_create_tagged_mesh", &create_tagged_mesh,
               nb::arg("mesh"), nb::arg("points").noconvert(), nb::arg("cell_kind"),
               nb::arg("cells").noconvert(), nb::arg("material_ids").noconvert(),
               nb::arg("boundaries").noconvert(), nb::arg("boundary_ids").noconvert(),
               nb::arg("cell_manifold_ids").noconvert(), nb::arg("boundary_manifold_ids").noconvert(),
               nb::arg("allow_interior_lines") = false);
    module.attr("_flat_manifold_id") = dealii::numbers::flat_manifold_id;
  }
}
