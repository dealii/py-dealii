#include "dof_support_points.h"
#include "native_types.h"
#include "dof_cell_bindings.h"
#include "triangulation_cell_bindings.h"
#include "assembly/evaluation_error.h"
#include "grid_out.h"
#include "kernel/assembly_bindings.h"

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <memory>
#include <stdexcept>

namespace nb = nanobind;

NB_MODULE(_native, module)
{
  using py_dealii::DofLayout;
  using py_dealii::Element;
  using py_dealii::Mesh;
  using Mapping = dealii::Mapping<2>;
  using LinearQuadMapping = dealii::MappingQ1<2>;
  using ScalarElement = dealii::FE_Q<2>;
  using SystemElement = dealii::FESystem<2>;

  auto triangulation = nb::class_<Mesh>(module, "Triangulation", nb::is_weak_referenceable());
  triangulation
    .def(nb::init<>())
    .def_prop_ro("dim", [](const Mesh &) { return 2; })
    .def_prop_ro("spacedim", [](const Mesh &) { return 2; })
    .def_prop_ro("generation", &Mesh::generation)
    .def("generate_unit_square", &Mesh::generate_unit_square,
         nb::arg("nx") = 1, nb::arg("ny") = 1, nb::kw_only(),
         nb::arg("colorize") = false)
    .def("subdivided_hyper_rectangle", &Mesh::subdivided_hyper_rectangle,
         nb::arg("repetitions"), nb::arg("p1"), nb::arg("p2"),
         nb::arg("colorize") = false)
    .def("subdivided_hyper_rectangle_with_simplices",
         &Mesh::subdivided_hyper_rectangle_with_simplices,
         nb::arg("repetitions"), nb::arg("p1"), nb::arg("p2"),
         nb::arg("colorize") = false)
    .def("reference_cell", &Mesh::reference_cell)
    .def("get_default_mapping", [](const Mesh &mesh) -> const Mapping & {
      mesh.native_reference_cell();
      // deal.II owns the shared default for this reference cell.
      return dealii::get_default_linear_mapping(mesh.native());
    }, nb::rv_policy::reference)
    .def("validate_mapping", &Mesh::validate_mapping, nb::arg("mapping"))
    .def("has_affine_cells", &Mesh::has_affine_cells)
    .def("refine_global", &Mesh::refine_global)
    .def("hyper_ball", &Mesh::hyper_ball, nb::arg("center"), nb::arg("radius"))
    .def("hyper_cube", &Mesh::hyper_cube,
         nb::arg("left") = 0.0, nb::arg("right") = 1.0, nb::kw_only(),
         nb::arg("colorize") = false)
    .def("hyper_shell", &Mesh::hyper_shell,
         nb::arg("center"), nb::arg("inner_radius"), nb::arg("outer_radius"),
         nb::arg("n_cells") = 0, nb::kw_only(), nb::arg("colorize") = false)
    .def("prepare_coarsening_and_refinement", &Mesh::prepare_coarsening_and_refinement)
    .def("execute_coarsening_and_refinement", &Mesh::execute_coarsening_and_refinement)
    .def("n_active_cells", [](const Mesh &mesh) {
      return mesh.native().n_active_cells();
    })
    .def("boundary_ids", &Mesh::boundary_ids);
  py_dealii::register_triangulation_cells(module, triangulation);

  nb::class_<Mapping>(module, "Mapping")
    .def_prop_ro("dim", [](const Mapping &) { return 2; })
    .def_prop_ro("spacedim", [](const Mapping &) { return 2; });

  nb::class_<LinearQuadMapping, Mapping>(module, "MappingQ1")
    .def(nb::init<>());

  nb::class_<Element>(module, "FiniteElement", nb::is_weak_referenceable())
    .def_prop_ro("degree", [](const Element &fe) { return fe.degree; })
    .def_prop_ro("n_components", [](const Element &fe) {
      return fe.n_components();
    })
    .def("n_dofs_per_cell", [](const Element &fe) {
      return fe.n_dofs_per_cell();
    });

  nb::class_<ScalarElement, Element>(module, "FE_Q")
    .def(nb::new_([](const unsigned int degree) {
      if (degree == 0)
        throw std::invalid_argument("FE_Q needs a positive degree");
      return std::make_unique<ScalarElement>(degree);
    }), nb::arg("degree"));

  nb::class_<dealii::FE_SimplexP<2>, Element>(module, "FE_SimplexP")
    .def(nb::new_([](const unsigned int degree) {
      if (degree != 1 && degree != 2)
        throw std::invalid_argument("FE_SimplexP supports degrees 1 and 2");
      return std::make_unique<dealii::FE_SimplexP<2>>(degree);
    }), nb::arg("degree"));

  nb::class_<SystemElement, Element>(module, "FESystem")
    .def(nb::new_([](const ScalarElement &base, const unsigned int multiplicity) {
      if (multiplicity == 0)
        throw std::invalid_argument("FESystem needs a positive multiplicity");
      return std::make_unique<SystemElement>(base, multiplicity);
    }), nb::arg("base_element"), nb::arg("multiplicity"));

  auto handler = nb::class_<DofLayout>(module, "DoFHandler");
  handler
    .def(nb::init<std::shared_ptr<Mesh>>(), nb::arg("triangulation"))
    .def_prop_ro("triangulation", &DofLayout::triangulation)
    .def_prop_ro("finite_element", &DofLayout::finite_element)
    .def_prop_ro("layout_generation", &DofLayout::layout_generation)
    .def("distribute_dofs", &DofLayout::distribute_dofs, nb::arg("element"))
    .def("n_dofs", [](const DofLayout &layout) { return layout.native().n_dofs(); });
  py_dealii::register_dof_cells(module, handler);
  py_dealii::register_dof_support_points(module);
  nb::exception<py_dealii::assembly::PointwiseEvaluationError>(
    module, "KernelDomainError", PyExc_RuntimeError);
  py_dealii::register_assembly(module);
  py_dealii::register_grid_out(module);
}
