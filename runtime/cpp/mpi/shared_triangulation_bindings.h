#pragma once

#include "discretization/native_types.h"
#include "mpi/communicator.h"

#include <nanobind/stl/shared_ptr.h>

#include <stdexcept>

#ifdef DEAL_II_WITH_MPI
#  include <deal.II/distributed/shared_tria.h>
#endif

namespace py_dealii
{
#ifdef DEAL_II_WITH_MPI
  template <int dim>
  const dealii::parallel::shared::Triangulation<dim> *
  shared_native(const TriangulationHandle<dim, dim> &mesh)
  {
    return dynamic_cast<const dealii::parallel::shared::Triangulation<dim> *>(
      &mesh.native());
  }
#endif

  template <int dim>
  void register_shared_triangulation(
    nanobind::class_<TriangulationHandle<dim, dim>> &triangulation)
  {
    using Mesh = TriangulationHandle<dim, dim>;
    triangulation.def("n_locally_owned_active_cells", [](const Mesh &mesh)
      -> dealii::types::global_cell_index {
#ifdef DEAL_II_WITH_MPI
      if (const auto *shared = shared_native(mesh))
        return shared->n_locally_owned_active_cells();
#endif
      return mesh.native().n_active_cells();
    });
#ifdef DEAL_II_WITH_MPI
    triangulation.def_prop_ro("_is_shared", [](const Mesh &mesh) {
      return shared_native(mesh) != nullptr;
    });
    triangulation.def_static("_shared", [](const nanobind::handle communicator) {
      using Native = typename Mesh::Native;
      using Shared = dealii::parallel::shared::Triangulation<dim>;

      // Keep the native communicator valid even when a cell or DoF handle
      // outlives the Python mesh. The native mesh itself borrows this handle.
      const auto borrowed = borrow_mpi_communicator(communicator);
      auto comm = std::shared_ptr<MPI_Comm>(
        new MPI_Comm(MPI_COMM_NULL),
        [](MPI_Comm *value) {
          int finalized = 0;
          MPI_Finalized(&finalized);
          if (!finalized && *value != MPI_COMM_NULL)
            MPI_Comm_free(value);
          delete value;
        });
      if (MPI_Comm_dup(borrowed, comm.get()) != MPI_SUCCESS)
        throw std::runtime_error("Could not duplicate the shared triangulation communicator");

      auto native = std::shared_ptr<Native>(
        new Shared(*comm), [comm](Native *mesh) { delete mesh; });
      return std::make_shared<Mesh>(std::move(native));
    }, nanobind::arg("comm"));
#endif
  }
} // namespace py_dealii
