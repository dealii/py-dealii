#ifndef PY_DEALII_NATIVE_BINDINGS_TEMPLATES_H
#define PY_DEALII_NATIVE_BINDINGS_TEMPLATES_H

#include "native_types.h"

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/fe/mapping_q1.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  template <int dim, int spacedim>
  auto
  register_discretization(nb::module_ &module)
  {
    using Mesh = TriangulationHandle<dim, spacedim>;
    using DofLayout = DofLayoutHandle<dim, spacedim>;
    using Element = dealii::FiniteElement<dim, spacedim>;
    using Mapping = dealii::Mapping<dim, spacedim>;
    using PolynomialMapping = dealii::MappingQ<dim, spacedim>;
    using LinearQuadMapping = dealii::MappingQ1<dim, spacedim>;
    using ScalarElement = dealii::FE_Q<dim, spacedim>;
    using GeometryElement = dealii::FE_Nothing<dim, spacedim>;
    using SystemElement = dealii::FESystem<dim, spacedim>;

    auto triangulation = nb::class_<Mesh>(module, "Triangulation", nb::is_weak_referenceable());
    triangulation.def(nb::init<>())
      .def_prop_ro("dim", [](const Mesh &) { return Mesh::dimension; })
      .def_prop_ro("spacedim", [](const Mesh &) { return Mesh::space_dimension; })
      .def_prop_ro("generation", &Mesh::generation)
      .def("reference_cell", &Mesh::reference_cell)
      .def("get_default_mapping", [](const Mesh &mesh) -> const Mapping & {
        mesh.native_reference_cell();
        // deal.II owns the shared default for this reference cell.
        return dealii::get_default_linear_mapping(mesh.native());
      }, nb::rv_policy::reference)
      .def("validate_mapping", &Mesh::validate_mapping, nb::arg("mapping"))
      .def("validate_mapping_compatibility", &Mesh::validate_mapping_compatibility,
           nb::arg("mapping"))
      .def("refine_global", &Mesh::refine_global)
      .def("n_active_cells", [](const Mesh &mesh) {
        return mesh.native().n_active_cells();
      })
      .def("cell_diameters", [](const Mesh &mesh) {
        std::vector<double> diameters(mesh.native().n_active_cells());
        for (const auto &cell : mesh.native().active_cell_iterators())
          diameters[cell->active_cell_index()] = cell->diameter();
        return diameters;
      })
      .def("boundary_ids", &Mesh::boundary_ids);

    if constexpr (dim == spacedim)
      triangulation.def("subdivided_hyper_rectangle", &Mesh::subdivided_hyper_rectangle,
                        nb::arg("repetitions"), nb::arg("p1"), nb::arg("p2"),
                        nb::arg("colorize") = false);

    if constexpr (dim == 2 && spacedim == 2)
      triangulation
        .def("generate_unit_square", &Mesh::generate_unit_square,
             nb::arg("nx") = 1, nb::arg("ny") = 1, nb::kw_only(),
             nb::arg("colorize") = false)
        .def("subdivided_hyper_rectangle_with_simplices",
             &Mesh::subdivided_hyper_rectangle_with_simplices,
             nb::arg("repetitions"), nb::arg("p1"), nb::arg("p2"),
             nb::arg("colorize") = false)
        .def("hyper_ball", &Mesh::hyper_ball, nb::arg("center"), nb::arg("radius"))
        .def("prepare_coarsening_and_refinement", &Mesh::prepare_coarsening_and_refinement)
        .def("execute_coarsening_and_refinement", &Mesh::execute_coarsening_and_refinement);

    nb::class_<Mapping>(module, "Mapping")
      .def_prop_ro("dim", [](const Mapping &) { return dim; })
      .def_prop_ro("spacedim", [](const Mapping &) { return spacedim; });

    nb::class_<PolynomialMapping, Mapping>(module, "MappingQ")
      .def(nb::new_([](const nb::handle degree) {
        if (PyBool_Check(degree.ptr()) || !PyIndex_Check(degree.ptr()))
          throw nb::type_error("MappingQ degree must be a positive integer");
        const auto integer = nb::steal<nb::object>(PyNumber_Index(degree.ptr()));
        if (!integer.is_valid())
          nb::raise_python_error();
        const auto value = PyLong_AsUnsignedLong(integer.ptr());
        if (PyErr_Occurred())
          nb::raise_python_error();
        if (value == 0 || value > std::numeric_limits<unsigned int>::max())
          throw nb::value_error("MappingQ degree is outside the positive native range");
        return std::make_unique<PolynomialMapping>(static_cast<unsigned int>(value));
      }), nb::arg("degree"))
      .def_prop_ro("degree", &PolynomialMapping::get_degree);

    nb::class_<LinearQuadMapping, PolynomialMapping>(module, "MappingQ1")
      .def(nb::init<>());

    nb::class_<Element>(module, "FiniteElement", nb::is_weak_referenceable())
      .def_prop_ro("dim", [](const Element &) { return Element::dimension; })
      .def_prop_ro("spacedim", [](const Element &) { return Element::space_dimension; })
      .def_prop_ro("degree", [](const Element &fe) { return fe.degree; })
      .def_prop_ro("n_components", [](const Element &fe) {
        return fe.n_components();
      })
      .def("n_dofs_per_cell", [](const Element &fe) {
        return fe.n_dofs_per_cell();
      });

    nb::class_<ScalarElement, Element>(module, "FE_Q")
      .def(nb::new_([](const nb::typed<nb::handle, nb::int_> degree) {
        if (PyBool_Check(degree.ptr()) || !PyIndex_Check(degree.ptr()))
          throw nb::type_error("FE_Q degree must be an integer");
        unsigned int value = 0;
        if (!nb::try_cast(degree, value) || value == 0)
          throw std::invalid_argument("FE_Q needs a positive degree representable by the native unsigned integer type");
        return std::make_unique<ScalarElement>(value);
      }), nb::arg("degree"));

    nb::class_<GeometryElement, Element>(module, "FE_Nothing")
      .def(nb::init<>());

    if constexpr (dim == 2 && spacedim == 2)
      nb::class_<dealii::FE_SimplexP<dim, spacedim>, Element>(module, "FE_SimplexP")
        .def(nb::new_([](const unsigned int degree) {
          if (degree != 1 && degree != 2)
            throw std::invalid_argument("FE_SimplexP supports degrees 1 and 2");
          return std::make_unique<dealii::FE_SimplexP<dim, spacedim>>(degree);
        }), nb::arg("degree"));

    const auto make_system = [](const ScalarElement &base, const unsigned int multiplicity) {
      if (multiplicity == 0)
        throw std::invalid_argument("FESystem needs a positive multiplicity");
      return std::make_unique<SystemElement>(base, multiplicity);
    };
    auto system = nb::class_<SystemElement, Element>(module, "FESystem");
    system.def(nb::new_(make_system), nb::arg("base_element"), nb::arg("multiplicity"));
    if constexpr (dim != 2 || spacedim != 2)
      system.def(nb::new_([](nb::handle base, const unsigned int) -> std::unique_ptr<SystemElement> {
        if (nb::hasattr(base, "dim") && nb::hasattr(base, "spacedim"))
          {
            const auto actual_dim = nb::cast<int>(base.attr("dim"));
            const auto actual_spacedim = nb::cast<int>(base.attr("spacedim"));
            if (actual_dim != dim || actual_spacedim != spacedim)
              throw std::invalid_argument(
                "FESystem expects dimensions (" + std::to_string(dim) + ", " +
                std::to_string(spacedim) + "), got (" + std::to_string(actual_dim) + ", " +
                std::to_string(actual_spacedim) + ")");
          }
        throw nb::type_error("FESystem expects a native FE_Q base element");
      }), nb::arg("base_element"), nb::arg("multiplicity"));

    auto handler = nb::class_<DofLayout>(module, "DoFHandler");
    handler.def(nb::init<std::shared_ptr<Mesh>>(), nb::arg("triangulation"))
      .def_prop_ro("dim", [](const DofLayout &) { return DofLayout::dimension; })
      .def_prop_ro("spacedim", [](const DofLayout &) { return DofLayout::space_dimension; })
      .def_prop_ro("triangulation", &DofLayout::triangulation)
      .def_prop_ro("finite_element", &DofLayout::finite_element)
      .def_prop_ro("layout_generation", &DofLayout::layout_generation)
      .def("distribute_dofs", &DofLayout::distribute_dofs, nb::arg("element"))
      .def("_cuthill_mckee", [](DofLayout &layout) {
        using Index = dealii::types::global_dof_index;
        using Indices = std::vector<Index>;
        auto indices = std::make_unique<Indices>(layout.cuthill_mckee());
        auto *storage = indices.get();
        nb::capsule owner(storage, [](void *p) noexcept { delete static_cast<Indices *>(p); });
        indices.release();
        return nb::ndarray<nb::numpy, Index, nb::ndim<1>>(
          storage->data(), {storage->size()}, owner);
      })
      .def("n_dofs", [](const DofLayout &layout) { return layout.native().n_dofs(); });
    return std::pair{triangulation, handler};
  }
} // namespace py_dealii

#endif
