#ifndef PY_DEALII_AFFINE_CONSTRAINTS_BINDINGS_H
#define PY_DEALII_AFFINE_CONSTRAINTS_BINDINGS_H

#include "assembly/affine_constraints_merge.h"
#include "assembly/affine_constraints_population.h"
#include "assembly/condensation_bindings.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <new>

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

  inline nb::tuple
  constraint_sequence(nb::handle value, const char *description)
  {
    if (PyUnicode_Check(value.ptr()) || PyBytes_Check(value.ptr()) || PyDict_Check(value.ptr()))
      throw nb::type_error(description);
    auto result = nb::steal<nb::tuple>(PySequence_Tuple(value.ptr()));
    if (!result.is_valid())
      throw nb::python_error();
    return result;
  }

  inline double
  constraint_weight(nb::handle value, const nb::handle real_type)
  {
    const auto is_real = PyObject_IsInstance(value.ptr(), real_type.ptr());
    if (is_real < 0)
      throw nb::python_error();
    if (is_real == 0 || PyBool_Check(value.ptr()))
      throw nb::type_error("constraint weights and inhomogeneity must be real numbers");
    const auto result = PyFloat_AsDouble(value.ptr());
    if (PyErr_Occurred())
      throw nb::python_error();
    if (!std::isfinite(result))
      throw std::invalid_argument("constraint weights and inhomogeneity must be finite");
    return result;
  }

  inline CustomConstraintRow
  parse_constraint_row(const ConstraintIndex index,
                       const ConstraintIndex size,
                       nb::handle entries,
                       nb::handle weights,
                       nb::handle inhomogeneity)
  {
    const nb::object real_type = nb::module_::import_("numbers").attr("Real");
    const auto items = constraint_sequence(entries, "expected a sequence of indices or pairs");
    CustomConstraintRow row{{}, constraint_weight(inhomogeneity, real_type)};
    row.entries.reserve(items.size());
    std::unordered_set<ConstraintIndex> masters;
    const auto append = [&](const nb::handle master, const double weight) {
      const auto target = constraint_index(master, size);
      if (target == index)
        throw std::invalid_argument("an affine constraint must not reference itself");
      if (!masters.insert(target).second)
        throw std::invalid_argument("duplicate master index in affine constraint");
      if (weight != 0.0)
        row.entries.emplace_back(target, weight);
    };

    if (weights.is_none())
      {
        for (const auto item : items)
          {
            const auto pair = constraint_sequence(item, "expected a (master, weight) pair");
            if (pair.size() != 2)
              throw std::invalid_argument("expected a (master, weight) pair");
            append(pair[0], constraint_weight(pair[1], real_type));
          }
      }
    else
      {
        const auto scalar = PyObject_IsInstance(weights.ptr(), real_type.ptr());
        if (scalar < 0)
          throw nb::python_error();
        if (scalar)
          {
            const auto weight = constraint_weight(weights, real_type);
            for (const auto item : items)
              append(item, weight);
          }
        else
          {
            const auto coefficients =
              constraint_sequence(weights, "expected a real weight or a sequence of weights");
            if (items.size() != coefficients.size())
              throw std::invalid_argument("constraint indices and weights must have equal lengths");
            for (std::size_t i = 0; i < items.size(); ++i)
              append(items[i], constraint_weight(coefficients[i], real_type));
          }
      }
    return row;
  }

  struct PendingConstraintForm
  {
    nb::object prepared;
  };

  inline std::optional<ConstraintIndex>
  constraint_pivot(nb::handle pivot, const ConstraintIndex size)
  {
    if (pivot.is_none())
      return std::nullopt;
    if (nb::isinstance(pivot, nb::module_::import_("numpy").attr("bool_")))
      throw nb::type_error("the DoF index must be an integer");
    return constraint_index(pivot, size);
  }

  template <typename State>
  void
  check_open_equations(const State &state)
  {
    state.require_mutable();
    state.validate_current_layout();
    if (state.closed)
      throw std::invalid_argument("cannot populate closed constraints");
  }

  inline PendingLinearEquation
  parse_linear_equation(const ConstraintIndex size,
                        nb::handle weights,
                        nb::handle value,
                        nb::handle pivot,
                        nb::handle indices = {})
  {
    const auto numpy = nb::module_::import_("numpy");
    const nb::object array_type = numpy.attr("ndarray");
    const auto as_vector = [&](nb::handle input, const char *description, const bool require_array) {
      const auto is_array = PyObject_IsInstance(input.ptr(), array_type.ptr());
      if (is_array < 0)
        throw nb::python_error();
      if (require_array && !is_array)
        throw nb::type_error("dense linear constraint weights must be a NumPy vector");
      if (is_array && nb::cast<unsigned int>(input.attr("ndim")) != 1)
        throw std::invalid_argument("linear constraint inputs must be one-dimensional");
      return constraint_sequence(input, description);
    };
    const nb::object bool_type = numpy.attr("bool_");
    const auto checked_index = [&](nb::handle input) {
      const auto boolean = PyObject_IsInstance(input.ptr(), bool_type.ptr());
      if (boolean < 0)
        throw nb::python_error();
      if (boolean)
        throw nb::type_error("the DoF index must be an integer");
      return constraint_index(input, size);
    };
    const nb::object real_type = nb::module_::import_("numbers").attr("Real");
    PendingLinearEquation equation{
      {}, constraint_weight(value, real_type),
      constraint_pivot(pivot, size), nullptr,
    };
    const bool sparse = indices.is_valid();
    const auto coefficients = as_vector(weights, "expected a vector of real weights", !sparse);
    if (sparse)
      {
        const auto locations = as_vector(indices, "expected a vector of DoF indices", false);
        if (locations.size() != coefficients.size())
          throw std::invalid_argument("linear constraint indices and weights must have equal lengths");
        std::unordered_set<ConstraintIndex> seen;
        for (std::size_t i = 0; i < locations.size(); ++i)
          {
            const auto index = checked_index(locations[i]);
            if (!seen.insert(index).second)
              throw std::invalid_argument("duplicate DoF index in linear constraint equation");
            if (const auto weight = constraint_weight(coefficients[i], real_type); weight != 0.)
              equation.coefficients.emplace_back(index, weight);
          }
        std::sort(equation.coefficients.begin(), equation.coefficients.end());
      }
    else
      {
        if (coefficients.size() != size)
          throw std::invalid_argument("dense linear constraint weights must match the DoF layout size");
        for (ConstraintIndex i = 0; i < size; ++i)
          if (const auto weight = constraint_weight(coefficients[i], real_type); weight != 0.)
            equation.coefficients.emplace_back(i, weight);
      }
    return equation;
  }

  template <typename State>
  void
  add_linear_equation(State &state, nb::handle weights, nb::handle value,
                      nb::handle pivot, nb::handle indices = {})
  {
    check_open_equations(state);
    auto equation = parse_linear_equation(state.size, weights, value, pivot, indices);
    // Conversion can invoke user code. Recheck before storing the owned representation.
    check_open_equations(state);
    state.pending_equations.push_back(std::move(equation));
  }

  template <typename State>
  void
  add_constraint_form(State &state, nb::handle form, nb::handle value, nb::handle pivot,
                      nb::handle mapping, nb::handle quadrature)
  {
    check_open_equations(state);
    const auto target = constraint_weight(value, nb::module_::import_("numbers").attr("Real"));
    const auto index = constraint_pivot(pivot, state.size);
    auto bound = nb::module_::import_("dealii.affine_constraints").attr("_bind_constraint_form")(
      form, nb::cast(state.layout), mapping, quadrature);
    check_open_equations(state);
    state.pending_equations.push_back({{}, target, index,
      std::make_shared<PendingConstraintForm>(PendingConstraintForm{std::move(bound)})});
  }

  template <typename State>
  void
  resolve_constraint_forms(State &state, std::vector<PendingLinearEquation> &equations)
  {
    nb::list forms;
    for (const auto &equation : equations)
      if (equation.form)
        forms.append(equation.form->prepared);
    if (forms.size() == 0)
      return;

    struct SamplingGuard
    {
      bool &active;
      explicit SamplingGuard(bool &active) : active(active) { active = true; }
      ~SamplingGuard() { active = false; }
    } guard(state.sampling_equations);
    const auto assembled = nb::cast<nb::tuple>(nb::module_::import_("dealii.affine_constraints")
      .attr("_assemble_constraint_forms")(forms));
    std::size_t next = 0;
    for (auto &equation : equations)
      if (equation.form)
        {
          auto resolved = parse_linear_equation(state.size, assembled[next++],
                                                nb::cast(equation.target), nb::none());
          equation.coefficients.swap(resolved.coefficients);
        }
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
      .def_prop_ro("_geometry_mapping", [](const State &state) { return state.geometry_mapping; })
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
      .def("_constrained_indices", [](const State &state) {
        state.validate();
        std::vector<dealii::types::global_dof_index> indices;
        indices.reserve(state.constraints.n_constraints());
        for (const auto &line : state.constraints.get_lines())
          indices.push_back(line.index);
        return indices;
      })
      .def("_validate_for", &State::validate_for, "layout"_a)
      .def("_system_snapshot", [](const std::shared_ptr<State> &state) {
        return state->system_owned ? state : state->system_snapshot();
      });

    if constexpr (dim == 2 && spacedim == 2)
      {
        nb::enum_<MergeConflictBehavior>(module, "MergeConflictBehavior")
          .value("no_conflicts_allowed", MergeConflictBehavior::no_conflicts_allowed)
          .value("left_object_wins", MergeConflictBehavior::left_object_wins)
          .value("right_object_wins", MergeConflictBehavior::right_object_wins);
        bind_condensation(cls);
        cls.def(nb::init<>())
          .def("__init__", [](State *state, const nb::object &dh) {
            std::shared_ptr<Layout> layout;
            if (!nb::try_cast(dh, layout, false))
              layout = nb::cast<std::shared_ptr<Layout>>(
                nb::module_::import_("dealii.affine_constraints")
                  .attr("_constructor_layout")(dh));
            if (!layout)
              throw nb::type_error("expected a dealii DoFHandler");
            const auto size = layout->native().n_dofs();
            const auto generation = layout->layout_generation();
            new (state) State();
            state->size = size;
            state->generation = generation;
            state->layout = std::move(layout);
          }, "dh"_a, "Open an empty constraint object on the current DoF layout.")
          .def("add_constraint", [](State &state, nb::handle i, nb::handle entries,
                                    nb::handle weights, nb::handle inhomogeneity) {
            state.validate_current_layout();
            if (state.closed)
              throw std::invalid_argument("cannot populate closed constraints");
            const auto index = constraint_index(i, state.size);
            auto row = parse_constraint_row(index, state.size, entries, weights, inhomogeneity);
            add_custom_constraint(state, index, std::move(row));
          }, "i"_a, "entries"_a, nb::arg("weights").none() = nb::none(),
             "inhomogeneity"_a = 0.0,
             "Add one affine row from (master, weight) pairs or indices and weights.")
          .def("merge", [](State &state, const State &other,
                            MergeConflictBehavior behavior, bool allow_different_local_lines) {
            merge_constraints(state, other, behavior, allow_different_local_lines,
                              [&](auto &pending) { resolve_constraint_forms(state, pending); });
          }, "other"_a,
               "conflict_behavior"_a = MergeConflictBehavior::no_conflicts_allowed,
               "allow_different_local_lines"_a = false,
               "Merge rows in place without modifying the source or changing the closed state.")
          .def("add_constraint", [](State &state, nb::handle weights, nb::handle value,
                                    nb::handle pivot, nb::handle mapping, nb::handle quadrature) {
            if (nb::isinstance(weights, nb::module_::import_("ufl").attr("Form")))
              add_constraint_form(state, weights, value, pivot, mapping, quadrature);
            else
              {
                if (!mapping.is_none() || !quadrature.is_none())
                  throw nb::type_error("mapping and quadrature apply to UFL constraint forms");
                add_linear_equation(state, weights, value, pivot);
              }
          }, "weights"_a, nb::kw_only(), "value"_a, nb::arg("pivot").none() = nb::none(),
             nb::arg("mapping").none() = nb::none(), nb::arg("quadrature").none() = nb::none(),
             "Queue dense weights or a rank-one UFL form for elimination at close().")
          .def("add_constraint", [](State &state, nb::handle indices, nb::handle weights,
                                    nb::handle value, nb::handle pivot) {
            add_linear_equation(state, weights, value, pivot, indices);
          }, nb::kw_only(), "indices"_a, "weights"_a, "value"_a,
             nb::arg("pivot").none() = nb::none(),
             "Queue a sparse linear equation for elimination at close().")
          .def("close", [](State &state) {
            state.validate_current_layout();
            if (state.closed)
              return;
            state.require_mutable();
            const auto &pending = state.pending_equations;
            if (std::none_of(pending.begin(), pending.end(),
                             [](const auto &equation) { return equation.form != nullptr; }))
              close_constraints(state, pending);
            else
              {
                auto equations = pending;
                resolve_constraint_forms(state, equations);
                close_constraints(state, equations);
              }
          })
          .def("_check_population", [](const State &state, const Layout &layout) {
            check_constraint_population(state, layout);
          }, "layout"_a)
          .def("_populate_hanging", &populate_hanging_constraints<Layout, dim, spacedim>,
               "layout"_a)
          .def("_populate_boundary", &populate_boundary_constraints<Layout, dim, spacedim>,
               "layout"_a, "generation"_a, "values"_a, "mapping"_a.none() = nb::none());
      }
  }
} // namespace py_dealii::assembly

#endif
