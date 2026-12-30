#ifndef PY_DEALII_AFFINE_CONSTRAINTS_BINDINGS_H
#define PY_DEALII_AFFINE_CONSTRAINTS_BINDINGS_H

#include "assembly/affine_constraints_population.h"
#include "assembly/condensation_bindings.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

namespace py_dealii::assembly
{
  namespace nb = nanobind;

  inline dealii::types::global_dof_index
  constraint_index(nb::handle index, const dealii::types::global_dof_index size)
  {
    if (!PyIndex_Check(index.ptr()) || PyBool_Check(index.ptr()))
      throw nb::type_error("the DoF index must be an integer");
    auto integer = nb::steal<nb::object>(PyNumber_Index(index.ptr()));
    if (!integer.is_valid())
      throw nb::python_error();
    dealii::types::global_dof_index result;
    if (!nb::try_cast(integer, result, false) || result >= size)
      throw std::out_of_range("the DoF index is out of range");
    return result;
  }

  template <typename Layout, int dim, int spacedim>
  void
  register_affine_constraints(
    nb::module_ &module,
    std::vector<double> (*apply)(const LayoutConstraints<Layout, dim, spacedim> &,
                                 const std::vector<double> &))
  {
    using State = LayoutConstraints<Layout, dim, spacedim>;
    using namespace nb::literals;
    auto cls = nb::class_<State>(module, "AffineConstraints")
      .def_prop_ro("dim", [](const State &) { return dim; })
      .def_prop_ro("spacedim", [](const State &) { return spacedim; })
      .def_prop_ro("_mapping", [](const State &state) { return state.mapping; })
      .def("is_constrained", [](const State &state, nb::handle i) {
        state.validate();
        return state.constraints.is_constrained(constraint_index(i, state.size));
      }, "i"_a)
      .def("inhomogeneity", [](const State &state, nb::handle i) {
        state.validate();
        return state.constraints.get_inhomogeneity(constraint_index(i, state.size));
      }, "i"_a)
      .def("entries", [](const State &state, nb::handle i) -> nb::object {
        state.validate();
        const auto *entries =
          state.constraints.get_constraint_entries(constraint_index(i, state.size));
        if (entries == nullptr)
          return nb::none();
        return nb::tuple(nb::cast(*entries));
      }, "i"_a)
      .def("distribute", [apply](const State &state, nb::object values) -> nb::object {
        state.validate();
        std::vector<double> array;
        if (nb::try_cast(values, array))
          return nb::cast(apply(state, array));
        return nb::module_::import_("dealii.affine_constraints")
          .attr("_distribute_function")(nb::cast(&state, nb::rv_policy::reference), values);
      }, "values"_a)
      .def("homogeneous", &State::homogeneous)
      .def("_validate_for", &State::validate_for, "layout"_a);

    if constexpr (dim == 2 && spacedim == 2)
      {
        bind_condensation(cls);
        cls.def(nb::init<>())
          .def("close", &close_constraints<Layout, dim, spacedim>)
          .def("_check_population", [](const State &state, const Layout &layout) {
            check_constraint_population(state, layout);
          }, "layout"_a)
          .def("_populate_hanging", &populate_hanging_constraints<Layout, dim, spacedim>,
               "layout"_a)
          .def("_populate_boundary", &populate_boundary_constraints<Layout, dim, spacedim>,
               "layout"_a, "generation"_a, "values"_a);
      }
  }
} // namespace py_dealii::assembly

#endif
