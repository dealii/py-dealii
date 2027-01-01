#pragma once

#include <deal.II/base/config.h>
#include <nanobind/nanobind.h>

#ifdef DEAL_II_WITH_MPI
#  include <mpi.h>
#endif

namespace py_dealii
{
#ifdef DEAL_II_WITH_MPI
  // Borrow for one operation. The caller must keep the Python owner alive and
  // prevent explicit Free or MPI finalization throughout native use.
  MPI_Comm borrow_mpi_communicator(nanobind::handle communicator);
#endif

  void register_mpi_communicators(nanobind::module_ &module);
}
