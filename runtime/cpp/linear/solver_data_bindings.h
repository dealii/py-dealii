#ifndef PY_DEALII_SOLVER_DATA_BINDINGS_H
#define PY_DEALII_SOLVER_DATA_BINDINGS_H

#include "linear/block_ssor.h"
#include "linear/solver_data.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <new>

namespace py_dealii::linear
{
  inline unsigned int
  basis_size(nanobind::handle value)
  {
    namespace nb = nanobind;
    if (!PyIndex_Check(value.ptr()) || PyBool_Check(value.ptr()))
      throw nb::type_error("max_basis_size must be an integer");
    auto index = nb::steal<nb::object>(PyNumber_Index(value.ptr()));
    if (!index.is_valid())
      throw nb::python_error();
    return nb::cast<unsigned int>(index);
  }

  inline void
  register_solver_data(nanobind::module_ &module)
  {
    namespace nb = nanobind;
    using namespace nb::literals;
    using Orthogonalization = dealii::LinearAlgebra::OrthogonalizationStrategy;

    nb::enum_<Orthogonalization>(module, "_GMRESOrthogonalizationStrategy")
      .value("modified_gram_schmidt", Orthogonalization::modified_gram_schmidt)
      .value("classical_gram_schmidt", Orthogonalization::classical_gram_schmidt)
      .value("delayed_classical_gram_schmidt", Orthogonalization::delayed_classical_gram_schmidt);

    const CGData cg;
    nb::class_<CGData>(module, "_CGAdditionalData", "Native conjugate gradient options.")
      .def(nb::init<bool>(), "use_default_residual"_a = cg.use_default_residual)
      .def_rw("use_default_residual", &CGData::use_default_residual)
      .def("_copy", [](const CGData &data) { return data; });

    const GMRESData gmres;
    nb::class_<GMRESData>(module, "_GMRESAdditionalData", "Native restarted GMRES options.")
      .def("__init__", [](GMRESData *data, nb::handle basis, bool right, bool default_residual,
                           bool reorthogonalize, bool batched, Orthogonalization strategy) {
        new (data) GMRESData(basis_size(basis), right, default_residual,
                             reorthogonalize, batched, strategy);
      }, "max_basis_size"_a = gmres.max_basis_size,
           "right_preconditioning"_a = gmres.right_preconditioning,
           "use_default_residual"_a = gmres.use_default_residual,
           "force_re_orthogonalization"_a = gmres.force_re_orthogonalization,
           "batched_mode"_a = gmres.batched_mode,
           "orthogonalization_strategy"_a = gmres.orthogonalization_strategy)
      .def_prop_rw("max_basis_size", [](const GMRESData &data) { return data.max_basis_size; },
                   [](GMRESData &data, nb::handle value) { data.max_basis_size = basis_size(value); })
      .def_rw("right_preconditioning", &GMRESData::right_preconditioning)
      .def_prop_rw("use_default_residual", [](const GMRESData &data) {
        return data.use_default_residual;
      }, [](GMRESData &data, bool value) {
        data.use_default_residual = value;
        data.residual_was_set = true;
      })
      .def_prop_ro("_residual_was_set", [](const GMRESData &data) { return data.residual_was_set; })
      .def_rw("force_re_orthogonalization", &GMRESData::force_re_orthogonalization)
      .def_rw("batched_mode", &GMRESData::batched_mode)
      .def_rw("orthogonalization_strategy", &GMRESData::orthogonalization_strategy)
      .def("_copy", [](const GMRESData &data) { return data; });

    const RichardsonData richardson;
    const auto checked_omega = [](nb::handle value) {
      const auto real = nb::module_::import_("numbers").attr("Real");
      const int valid = PyObject_IsInstance(value.ptr(), real.ptr());
      if (valid < 0)
        throw nb::python_error();
      if (!valid || PyBool_Check(value.ptr()))
        throw nb::type_error("Richardson omega must be a real number");
      const auto omega = PyFloat_AsDouble(value.ptr());
      if (PyErr_Occurred())
        throw nb::python_error();
      if (!std::isfinite(omega))
        throw std::invalid_argument("Richardson omega must be finite");
      return omega;
    };
    nb::class_<RichardsonData>(module, "_RichardsonAdditionalData", "Native Richardson options.")
      .def("__init__", [checked_omega](RichardsonData *data, nb::handle omega, bool preconditioned) {
        new (data) RichardsonData(checked_omega(omega), preconditioned);
      }, "omega"_a = richardson.omega,
         "use_preconditioned_residual"_a = richardson.use_preconditioned_residual)
      .def_prop_rw("omega", [](const RichardsonData &data) { return data.omega; },
                   [checked_omega](RichardsonData &data, nb::handle omega) {
                     data.omega = checked_omega(omega);
                   })
      .def_rw("use_preconditioned_residual", &RichardsonData::use_preconditioned_residual)
      .def("_copy", [](const RichardsonData &data) { return data; });

    nb::class_<UMFPACKData>(module, "_UMFPACKAdditionalData", "Empty native UMFPACK options.")
      .def(nb::init<>())
      .def("_copy", [](const UMFPACKData &data) { return data; });

    nb::enum_<BlockSSORInversion>(module, "_BlockSSORInversion")
      .value("gauss_jordan", BlockSSORInversion::gauss_jordan)
      .value("householder", BlockSSORInversion::householder)
      .value("svd", BlockSSORInversion::svd);

    const auto checked_block_size = [](nb::handle value) {
      if (!PyIndex_Check(value.ptr()) || PyBool_Check(value.ptr()))
        throw nb::type_error("block_size must be an integer");
      auto index = nb::steal<nb::object>(PyNumber_Index(value.ptr()));
      if (!index.is_valid())
        throw nb::python_error();
      return nb::cast<dealii::types::global_dof_index>(index);
    };
    const BlockSSORData defaults(1);
    nb::class_<BlockSSORData>(module, "_BlockSSORAdditionalData", "Native BlockSSOR options.")
      .def("__init__", [checked_block_size](BlockSSORData *data, nb::handle size,
                                           double relaxation, bool invert, bool same) {
        new (data) BlockSSORData(checked_block_size(size), relaxation, invert, same);
      }, "block_size"_a, "relaxation"_a = defaults.relaxation,
           "invert_diagonal"_a = defaults.invert_diagonal, "same_diagonal"_a = defaults.same_diagonal)
      .def_prop_rw("block_size", [](const BlockSSORData &data) { return data.block_size; },
                   [checked_block_size](BlockSSORData &data, nb::handle value) {
                     data.block_size = checked_block_size(value);
                   })
      .def_rw("relaxation", &BlockSSORData::relaxation)
      .def_rw("invert_diagonal", &BlockSSORData::invert_diagonal)
      .def_rw("same_diagonal", &BlockSSORData::same_diagonal)
      .def_rw("inversion", &BlockSSORData::inversion)
      .def_rw("threshold", &BlockSSORData::threshold)
      .def("_copy", [](const BlockSSORData &data) { return data; });

    nb::class_<BlockSSORSetup>(module, "_BlockSSORSetup")
      .def("settings", [](const BlockSSORSetup &setup) { return setup.settings(); })
      .def("apply", &BlockSSORSetup::apply);
  }
} // namespace py_dealii::linear

#endif
