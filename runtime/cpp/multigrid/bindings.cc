#include "components.h"
#include "assembly/constrained_scatter.h"
#include "discretization/native_types.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    template <int dim, int spacedim>
    using SparseOperator = assembly::SparseOperator<DofLayoutHandle<dim, spacedim>>;

    template <int dim, int spacedim>
    multigrid::LevelMatrix
    borrow_matrix(nb::handle object)
    {
      const auto owner = nb::cast<std::shared_ptr<SparseOperator<dim, spacedim>>>(object);
      return {{owner, &owner->entries}, [owner] { owner->validate(); }};
    }

    multigrid::LevelMatrix
    level_matrix(nb::handle object)
    {
#define PY_DEALII_PAIR(dim, spacedim) \
      if (nb::isinstance<SparseOperator<dim, spacedim>>(object)) \
        return borrow_matrix<dim, spacedim>(object);
#include "native_pairs.inc"
#undef PY_DEALII_PAIR
      throw nb::type_error("a multigrid level requires a native serial SparseMatrix");
    }

    multigrid::Vector
    native_vector(const std::vector<double> &source)
    {
      multigrid::Vector result(source.size());
      std::copy(source.begin(), source.end(), result.begin());
      return result;
    }

    std::vector<double>
    coefficients(const multigrid::Vector &vector)
    {
      return {vector.begin(), vector.end()};
    }
  }

  void
  register_multigrid_components(nb::module_ &module)
  {
    using namespace multigrid;
    nb::class_<SOR::AdditionalData>(module, "_MGSORAdditionalData")
      .def(nb::init<double>(), nb::arg("relaxation") = 1.)
      .def_rw("relaxation", &SOR::AdditionalData::relaxation);
    nb::class_<Householder>(module, "_MGCoarseGridHouseholder")
      .def(nb::init<>())
      .def("initialize", [](Householder &solver, nb::handle matrix) {
        solver.initialize(level_matrix(matrix));
      }, nb::arg("matrix"))
      .def("solve", [](const Householder &solver, unsigned int level, const std::vector<double> &rhs) {
        return coefficients(solver.solve(level, native_vector(rhs)));
      }, nb::arg("level"), nb::arg("rhs"));

    nb::class_<Smoother>(module, "_MGSmootherRelaxation")
      .def(nb::init<unsigned int, bool, bool>(), nb::arg("steps"), nb::arg("symmetric"),
           nb::arg("transpose"))
      .def("initialize", [](Smoother &smoother, unsigned int first_level,
                            const nb::list &matrices, const SOR::AdditionalData &data) {
        std::vector<LevelMatrix> levels;
        levels.reserve(nb::len(matrices));
        for (nb::handle matrix : matrices)
          levels.push_back(level_matrix(matrix));
        smoother.initialize(first_level, std::move(levels), data);
      }, nb::arg("first_level"), nb::arg("matrices"), nb::arg("additional_data"))
      .def("apply", [](const Smoother &smoother, unsigned int level, const std::vector<double> &rhs) {
        return coefficients(smoother.apply(level, native_vector(rhs)));
      }, nb::arg("level"), nb::arg("rhs"))
      .def("smooth", [](const Smoother &smoother, unsigned int level,
                        const std::vector<double> &solution, const std::vector<double> &rhs) {
        return coefficients(smoother.smooth(level, native_vector(solution), native_vector(rhs)));
      }, nb::arg("level"), nb::arg("solution"), nb::arg("rhs"))
      .def_prop_rw("steps", &Smoother::get_steps, &Smoother::set_steps)
      .def_prop_rw("symmetric", &Smoother::get_symmetric, &Smoother::set_symmetric)
      .def_prop_rw("transpose", &Smoother::get_transpose, &Smoother::set_transpose)
      .def_prop_ro("min_level", &Smoother::min_level)
      .def_prop_ro("max_level", &Smoother::max_level)
      .def_prop_ro("additional_data", &Smoother::settings);
  }
}
