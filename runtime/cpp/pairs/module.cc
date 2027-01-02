#include "assembly/evaluation_error.h"
#include "discretization/data_out.h"
#include "discretization/fe_interpolation.h"
#include "discretization/fe_point_evaluation.h"
#include "discretization/index_set.h"
#include "discretization/mesh_motion.h"
#include "discretization/native_types.h"
#include "discretization/point_values.h"
#include "discretization/quadrature_data.h"
#include "discretization/sparsity_patterns.h"
#include "output/convergence_table.h"
#include "discretization/point_source.h"
#include "linear/solver_data_bindings.h"
#include "mpi/communicator.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <map>
#include <string>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  void register_parameter_handler(nb::module_ &);
  void register_quadrature(nb::module_ &);
  void register_multigrid_components(nb::module_ &);
  void register_discrete_time(nb::module_ &);

#define PY_DEALII_PAIR(dim, spacedim) void register_pair_##dim##_##spacedim(nb::module_ &);
#include "native_pairs.inc"
#undef PY_DEALII_PAIR
}

NB_MODULE(_native, module)
{
  nb::exception<py_dealii::assembly::PointwiseEvaluationError>(
    module, "KernelDomainError", PyExc_RuntimeError);

  py_dealii::register_convergence_table(module);
  py_dealii::register_index_set(module);
  py_dealii::register_parameter_handler(module);
  py_dealii::linear::register_solver_data(module);

  using Smoothing = py_dealii::MeshSmoothing;
  nb::enum_<Smoothing>(module, "MeshSmoothing", nb::is_flag())
    .value("none", Smoothing::none)
    .value("limit_level_difference_at_vertices", Smoothing::limit_level_difference_at_vertices)
    .value("eliminate_unrefined_islands", Smoothing::eliminate_unrefined_islands)
    .value("patch_level_1", Smoothing::patch_level_1)
    .value("coarsest_level_1", Smoothing::coarsest_level_1)
    .value("allow_anisotropic_smoothing", Smoothing::allow_anisotropic_smoothing)
    .value("eliminate_refined_inner_islands", Smoothing::eliminate_refined_inner_islands)
    .value("eliminate_refined_boundary_islands", Smoothing::eliminate_refined_boundary_islands)
    .value("do_not_produce_unrefined_islands", Smoothing::do_not_produce_unrefined_islands)
    .value("smoothing_on_refinement", Smoothing::smoothing_on_refinement)
    .value("smoothing_on_coarsening", Smoothing::smoothing_on_coarsening)
    .value("maximum_smoothing", Smoothing::maximum_smoothing);
  py_dealii::register_mpi_communicators(module);

  std::map<std::pair<int, int>, std::string> modules;
  const auto add_pair = [&](const int dim, const int spacedim, auto register_types) {
    // Keep the original module and Python type identities for (2, 2).
    auto backend = module;
    if (dim != 2 || spacedim != 2)
      {
        const auto name = "_pair_" + std::to_string(dim) + "_" + std::to_string(spacedim);
        backend = module.def_submodule(name.c_str());
      }
    register_types(backend);
    modules.emplace(std::pair(dim, spacedim), nb::cast<std::string>(backend.attr("__name__")));
  };
#define PY_DEALII_PAIR(dim, spacedim) \
  add_pair(dim, spacedim, [](nb::module_ &backend) { \
    py_dealii::register_pair_##dim##_##spacedim(backend); \
    py_dealii::register_data_out<dim, spacedim>(backend); \
    py_dealii::register_mesh_motion<dim, spacedim>(backend); \
    py_dealii::register_quadrature_data<dim, spacedim>(backend); \
    py_dealii::register_point_values<dim, spacedim>(backend); \
    py_dealii::register_fe_interpolation<dim, spacedim>(backend); \
    py_dealii::register_boundary_dofs<dim, spacedim>(backend); \
    py_dealii::register_point_source<dim, spacedim>(backend); \
  });
#include "native_pairs.inc"
#undef PY_DEALII_PAIR

  py_dealii::register_multigrid_components(module);
  py_dealii::register_sparsity_patterns(module);
  py_dealii::register_quadrature(module);
  py_dealii::register_fe_point_evaluation(module);
  py_dealii::register_discrete_time(module);

  module.def("_for_dimensions", [modules = std::move(modules)](const int dim, const int spacedim) -> nb::object {
    const auto entry = modules.find({dim, spacedim});
    if (entry == modules.end())
      return nb::none();
    return nb::module_::import_(entry->second.c_str());
  }, nb::arg("dim"), nb::arg("spacedim"));
}
