#include "mpi/communicator.h"

#include <nanobind/stl/string.h>

#include <stdexcept>
#include <string>

#if defined(DEAL_II_WITH_MPI) && (defined(__unix__) || defined(__APPLE__))
#  include <dlfcn.h>
#endif

namespace py_dealii
{
  namespace nb = nanobind;

#ifdef DEAL_II_WITH_MPI
  MPI_Comm borrow_mpi_communicator(const nb::handle communicator)
  {
    auto mpi = nb::module_::import_("mpi4py.MPI");
    const auto type = mpi.attr("Comm");
    const int is_communicator = PyObject_IsInstance(communicator.ptr(), type.ptr());
    if (is_communicator < 0)
      throw nb::python_error();
    if (!is_communicator)
      throw nb::type_error("comm must be an mpi4py.MPI.Comm or None");

    int initialized = 0;
    int finalized = 0;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (!initialized || finalized)
      throw std::runtime_error("the native MPI runtime must be initialized and active");

#if defined(__unix__) || defined(__APPLE__)
    const auto path = nb::cast<std::string>(mpi.attr("__file__"));
    void *extension = dlopen(path.c_str(), RTLD_NOLOAD | RTLD_NOW);
    if (extension == nullptr)
      throw std::runtime_error("could not identify the loaded mpi4py MPI runtime");
    const auto symbol = dlsym(extension, "MPI_Get_library_version");
    dlclose(extension);
    if (symbol != reinterpret_cast<void *>(&MPI_Get_library_version))
      throw std::runtime_error("mpi4py and deal.II must use the same MPI library");
#else
    throw std::runtime_error("MPI runtime identity verification is unavailable on this platform");
#endif

    if (!nb::cast<bool>(type.attr("__bool__")(communicator)))
      throw nb::value_error("comm must be live and cannot be MPI.COMM_NULL");
    const auto native = MPI_Comm_f2c(nb::cast<MPI_Fint>(type.attr("py2f")(communicator)));
    int intercommunicator = 0;
    MPI_Comm_test_inter(native, &intercommunicator);
    if (intercommunicator)
      throw nb::value_error("comm must be an MPI intracommunicator");
    return native;
  }
#endif

  void register_mpi_communicators(nb::module_ &module)
  {
#ifdef DEAL_II_WITH_MPI
    module.attr("_mpi_enabled") = nb::bool_(true);
    module.def("_validate_mpi_communicator", [](const nb::handle communicator) {
      borrow_mpi_communicator(communicator);
    });
    module.def("_compatible_mpi_communicators", [](const nb::handle first,
                                                  const nb::handle second) {
      const auto lhs = borrow_mpi_communicator(first);
      const auto rhs = borrow_mpi_communicator(second);
      int comparison = MPI_UNEQUAL;
      MPI_Comm_compare(lhs, rhs, &comparison);
      return comparison == MPI_IDENT || comparison == MPI_CONGRUENT;
    });
#else
    module.attr("_mpi_enabled") = nb::bool_(false);
    module.def("_validate_mpi_communicator", [](const nb::handle) {
      throw std::runtime_error("the installed deal.II runtime was built without MPI");
    });
#endif
#ifdef DEAL_II_WITH_PETSC
    module.attr("_petsc_enabled") = nb::bool_(true);
#else
    module.attr("_petsc_enabled") = nb::bool_(false);
#endif
  }
}
