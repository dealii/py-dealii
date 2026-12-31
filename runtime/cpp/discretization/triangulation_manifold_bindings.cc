#include "triangulation_manifold_bindings.h"

#include <deal.II/grid/manifold_lib.h>

#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using SphericalManifold = dealii::SphericalManifold<2, 2>;

    dealii::types::manifold_id
    manifold_id(const nb::handle value)
    {
      if (!PyLong_Check(value.ptr()) || PyBool_Check(value.ptr()))
        throw nb::type_error("manifold_id must be an integer");
      const auto id = PyLong_AsUnsignedLong(value.ptr());
      if (PyErr_Occurred() || id > dealii::numbers::flat_manifold_id)
        {
          PyErr_Clear();
          throw std::invalid_argument("manifold_id is outside the native unsigned integer range");
        }
      return static_cast<dealii::types::manifold_id>(id);
    }
  } // namespace

  template <>
  void
  TriangulationHandle<2, 2>::set_manifold(
    const dealii::types::manifold_id id, const dealii::Manifold<2, 2> &manifold)
  {
    if (id == dealii::numbers::flat_manifold_id)
      throw std::invalid_argument("cannot replace the reserved flat manifold ID");
    // deal.II clones the manifold into storage owned by the triangulation.
    ++manifold_generation;
    triangulation.set_manifold(id, manifold);
  }

  template <>
  void
  TriangulationHandle<2, 2>::set_all_manifold_ids_on_boundary(
    const dealii::types::manifold_id id)
  {
    if (triangulation.n_cells() == 0)
      throw std::invalid_argument("the triangulation must contain cells");
    ++manifold_generation;
    triangulation.set_all_manifold_ids_on_boundary(id);
  }

  void
  register_triangulation_manifolds(nb::module_ &module, nb::class_<Mesh> &triangulation)
  {
    nb::class_<SphericalManifold>(module, "SphericalManifold", nb::is_weak_referenceable())
      .def(nb::new_([](const std::vector<double> &center) {
        if (center.size() != 2 || !std::isfinite(center[0]) || !std::isfinite(center[1]))
          throw std::invalid_argument("SphericalManifold needs two finite center coordinates");
        return std::make_unique<SphericalManifold>(dealii::Point<2>(center[0], center[1]));
      }), nb::arg("center") = std::vector<double>{0., 0.})
      .def_prop_ro("dim", [](const SphericalManifold &) { return 2; })
      .def_prop_ro("spacedim", [](const SphericalManifold &) { return 2; });

    triangulation
      .def("set_manifold", [](Mesh &mesh, const nb::handle id, const SphericalManifold &manifold) {
        mesh.set_manifold(manifold_id(id), manifold);
      }, nb::arg("manifold_id"), nb::arg("manifold"))
      .def("set_all_manifold_ids_on_boundary", [](Mesh &mesh, const nb::handle id) {
        mesh.set_all_manifold_ids_on_boundary(manifold_id(id));
      }, nb::arg("manifold_id"));
  }
} // namespace py_dealii
