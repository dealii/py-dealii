#include "mpi/petsc_bindings.h"

#ifdef PY_DEALII_WITH_PETSC_MPI
#  include "discretization/sparsity_patterns.h"
#  include "mpi/communicator.h"

#  include <deal.II/lac/petsc_sparse_matrix.h>
#  include <deal.II/lac/petsc_vector.h>
#  include <deal.II/lac/sparsity_pattern.h>

#  include <nanobind/stl/pair.h>
#  include <nanobind/stl/string.h>
#  include <nanobind/stl/vector.h>

#  include <algorithm>
#  include <cmath>
#  include <cstdint>
#  include <limits>
#  include <memory>
#  include <stdexcept>
#  include <string>

#  if defined(__unix__) || defined(__APPLE__)
#    include <dlfcn.h>
#  endif
#endif

namespace py_dealii
{
  namespace nb = nanobind;

#ifdef PY_DEALII_WITH_PETSC_MPI
  namespace
  {
    using Index = dealii::types::global_dof_index;
    using Set = dealii::IndexSet;
    using Vector = dealii::PETScWrappers::MPI::Vector;
    using Matrix = dealii::PETScWrappers::MPI::SparseMatrix;

    constexpr unsigned int adding = 1;
    constexpr unsigned int inserting = 2;
    constexpr auto max_update_count =
      std::min(static_cast<std::uint64_t>(std::numeric_limits<PetscInt>::max()),
               static_cast<std::uint64_t>(std::numeric_limits<Index>::max()));

    bool owns_petsc = false;
    unsigned int open_objects = 0;

    void
    check_petsc(const PetscErrorCode result, const char *operation)
    {
      if (result != 0)
        throw std::runtime_error(std::string(operation) + " failed with PETSc error " +
                                 std::to_string(result));
    }

    bool
    mpi_active()
    {
      int initialized = 0, finalized = 0;
      MPI_Initialized(&initialized);
      MPI_Finalized(&finalized);
      return initialized && !finalized;
    }

    bool
    petsc_active()
    {
      if (!mpi_active())
        return false;
      PetscBool initialized = PETSC_FALSE, finalized = PETSC_FALSE;
      return PetscInitialized(&initialized) == 0 &&
             PetscFinalized(&finalized) == 0 && initialized && !finalized;
    }

    bool
    same_communicator(const MPI_Comm first, const MPI_Comm second)
    {
      int result = MPI_UNEQUAL;
      MPI_Comm_compare(first, second, &result);
      return result == MPI_IDENT || result == MPI_CONGRUENT;
    }

    void
    require_collectively(const MPI_Comm comm, const bool valid, const char *message)
    {
      int local = valid ? 1 : 0, global = 0;
      MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_MIN, comm);
      if (!global)
        throw std::invalid_argument(message);
    }

    void
    check_optional_petsc_library(const nb::handle extension)
    {
      if (!PyModule_Check(extension.ptr()) ||
          nb::cast<std::string>(extension.attr("__name__")) != "petsc4py.PETSc")
        throw nb::type_error("expected the loaded petsc4py.PETSc module");
#  if defined(__unix__) || defined(__APPLE__)
      const auto path = nb::cast<std::string>(extension.attr("__file__"));
      void *loaded = dlopen(path.c_str(), RTLD_NOLOAD | RTLD_NOW);
      if (loaded == nullptr)
        throw std::runtime_error("could not identify the loaded petsc4py PETSc runtime");
      const auto symbol = dlsym(loaded, "PetscGetVersion");
      dlclose(loaded);
      if (symbol != reinterpret_cast<void *>(&PetscGetVersion))
        throw std::runtime_error("petsc4py and deal.II must use the same PETSc library");
#  else
      throw std::runtime_error("PETSc runtime identity verification is unavailable on this platform");
#  endif
    }

    void
    finalize_petsc(const bool explicit_request)
    {
      if (!owns_petsc || !petsc_active())
        return;

      int local = open_objects == 0 ? 1 : 0, all_closed = 0;
      MPI_Allreduce(&local, &all_closed, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
      if (!all_closed)
        {
          if (explicit_request)
            throw std::runtime_error("close all distributed PETSc objects before finalization");
          return;
        }

      check_petsc(PetscFinalize(), "PetscFinalize");
      owns_petsc = false;
    }

    MPI_Comm
    initialize_petsc(const nb::handle communicator)
    {
      const auto comm = borrow_mpi_communicator(communicator);
      const auto modules = nb::module_::import_("sys").attr("modules");
      if (const auto optional = PyDict_GetItemString(modules.ptr(), "petsc4py.PETSc"))
        check_optional_petsc_library(nb::handle(optional));

      PetscBool initialized = PETSC_FALSE, finalized = PETSC_FALSE;
      check_petsc(PetscInitialized(&initialized), "PetscInitialized");
      check_petsc(PetscFinalized(&finalized), "PetscFinalized");
      if (finalized)
        throw std::runtime_error("the native PETSc runtime has already been finalized");
      if (!initialized)
        {
          if (!same_communicator(comm, MPI_COMM_WORLD))
            throw std::invalid_argument("initialize PETSc collectively on MPI.COMM_WORLD before using a subcommunicator");
          check_petsc(PetscInitializeNoArguments(), "PetscInitializeNoArguments");
          owns_petsc = true;
          nb::module_::import_("atexit").attr("register")(
            nb::cpp_function([] { finalize_petsc(false); }));
        }
      return comm;
    }

    void
    check_partition(const MPI_Comm comm, const Set &owned)
    {
      const auto size = owned.size();
      require_collectively(comm, owned.is_contiguous() &&
                           size <= static_cast<std::uint64_t>(std::numeric_limits<PetscInt>::max()),
                           "owned IndexSets must have contiguous ranges and sizes representable by PETSc");
      const std::uint64_t local_size = size;
      std::uint64_t minimum = 0, maximum = 0;
      MPI_Allreduce(&local_size, &minimum, 1, MPI_UINT64_T, MPI_MIN, comm);
      MPI_Allreduce(&local_size, &maximum, 1, MPI_UINT64_T, MPI_MAX, comm);
      if (minimum != maximum)
        throw std::invalid_argument("owned IndexSets must partition a common global size in communicator rank order");
      require_collectively(comm, owned.is_ascending_and_one_to_one(comm),
                           "owned IndexSets must be contiguous and ascend in communicator rank order");
    }

    struct NativeDeleter
    {
      template <typename T>
      void operator()(T *value) const
      {
        // PETSc object destructors cannot run after an externally finalized MPI.
        if (petsc_active())
          delete value;
      }
    };

    class DistributedState
    {
    public:
      explicit DistributedState(const nb::handle communicator)
      {
        const auto source = initialize_petsc(communicator);
        if (MPI_Comm_dup(source, &comm) != MPI_SUCCESS)
          throw std::runtime_error("could not duplicate the PETSc communicator");
        ++open_objects;
      }

      DistributedState(const DistributedState &) = delete;
      DistributedState &operator=(const DistributedState &) = delete;

      ~DistributedState() { close(); }

      void
      close()
      {
        if (comm != MPI_COMM_NULL)
          {
            if (mpi_active())
              MPI_Comm_free(&comm);
            comm = MPI_COMM_NULL;
            --open_objects;
          }
      }

      MPI_Comm
      communicator() const
      {
        if (comm == MPI_COMM_NULL || !petsc_active())
          throw std::runtime_error("the distributed PETSc object is closed or its runtime is inactive");
        return comm;
      }

      void
      begin(const bool add)
      {
        communicator();
        const auto mode = add ? adding : inserting;
        if (pending != 0 && pending != mode)
          throw std::invalid_argument("compress pending PETSc updates before switching between add and insert");
        pending = mode;
      }

      bool
      is_assembled() const
      {
        return pending == 0;
      }

      void
      require_local_assembly() const
      {
        communicator();
        if (!is_assembled())
          throw std::invalid_argument("compress pending PETSc updates before reading entries");
      }

      void
      require_collective_assembly() const
      {
        require_collectively(communicator(), is_assembled(),
                             "compress pending PETSc updates on all ranks before this collective operation");
      }

      template <typename Native>
      void
      compress(Native &object, const bool add)
      {
        const auto request = add ? adding : inserting;
        unsigned int local = pending | (request << 2), global = 0;
        MPI_Allreduce(&local, &global, 1, MPI_UNSIGNED, MPI_BOR, communicator());
        if ((global >> 2) != request || (global & 3u & ~request) != 0)
          throw std::invalid_argument("compress must match add or insert on every rank with pending PETSc updates");
        object.compress(add ? dealii::VectorOperation::add : dealii::VectorOperation::insert);
        pending = 0;
      }

    private:
      MPI_Comm comm = MPI_COMM_NULL;
      unsigned int pending = 0;
    };

    void
    check_indices(const std::vector<Index> &indices, const Index size)
    {
      if (std::any_of(indices.begin(), indices.end(), [size](Index i) { return i >= size; }))
        throw std::invalid_argument("an entry index is outside the PETSc object's global shape");
    }

    void
    check_entries(const std::vector<double> &values)
    {
      if (std::any_of(values.begin(), values.end(), [](double value) { return !std::isfinite(value); }))
        throw std::invalid_argument("PETSc entries must be finite real numbers");
    }

    class VectorHandle
    {
    public:
      VectorHandle(const Set &indices, const nb::handle communicator)
        : state(communicator)
      {
        reinit(indices);
      }

      void
      reinit(const Set &indices)
      {
        state.require_collective_assembly();
        const auto comm = state.communicator();
        check_partition(comm, indices);
        std::unique_ptr<Vector, NativeDeleter> candidate(new Vector(indices, comm));
        owned = indices;
        vector.swap(candidate);
      }

      void
      update(const std::vector<Index> &indices, const std::vector<double> &values, const bool add)
      {
        state.communicator();
        if (indices.size() != values.size() ||
            indices.size() > max_update_count)
          throw std::invalid_argument("PETSc vector indices and values need matching supported lengths");
        check_indices(indices, owned.size());
        check_entries(values);
        if (indices.empty())
          return;
        state.begin(add);
        if (add)
          vector->add(indices, values);
        else
          vector->set(indices, values);
      }

      void compress(const bool add) { state.compress(*native(), add); }
      Set ownership() const { return native()->locally_owned_elements(); }
      Index size() const { return native()->size(); }
      Index local_size() const { return native()->locally_owned_size(); }

      double entry(const Index i) const
      {
        state.require_local_assembly();
        if (i >= owned.size() || !owned.is_element(i))
          throw nb::index_error("PETSc vector entry must be locally owned");
        return (*vector)(i);
      }

      std::vector<double> local_values() const
      {
        state.require_local_assembly();
        const std::vector<Index> indices(owned.begin(), owned.end());
        std::vector<double> values(indices.size());
        vector->extract_subvector_to(indices, values);
        return values;
      }

      double l1_norm() const { state.require_collective_assembly(); return vector->l1_norm(); }
      double l2_norm() const { state.require_collective_assembly(); return vector->l2_norm(); }
      double linfty_norm() const { state.require_collective_assembly(); return vector->linfty_norm(); }

      void close() { vector.reset(); state.close(); }

    private:
      friend class MatrixHandle;
      Vector *native() const { state.communicator(); return vector.get(); }

      DistributedState state;
      std::unique_ptr<Vector, NativeDeleter> vector;
      Set owned;
    };

    class MatrixHandle
    {
    public:
      MatrixHandle(const Set &rows, const Set &columns, const nb::handle pattern,
                   const nb::handle communicator)
        : state(communicator)
      {
        reinit(rows, columns, pattern);
      }

      void
      reinit(const Set &rows, const Set &columns, const nb::handle pattern)
      {
        state.require_collective_assembly();
        const auto comm = state.communicator();
        check_partition(comm, rows);
        check_partition(comm, columns);
        const auto *dynamic = nb::isinstance<DynamicPattern>(pattern) ?
          &nb::cast<const DynamicPattern &>(pattern) : nullptr;
        const auto *compressed = nb::isinstance<CompressedPattern>(pattern) ?
          &nb::cast<const CompressedPattern &>(pattern) : nullptr;
        require_collectively(comm, dynamic || compressed,
                             "PETSc sparsity must be a DynamicSparsityPattern or SparsityPattern on every rank");
        require_collectively(comm, dynamic ?
                             dynamic->entries->n_rows() == rows.size() && dynamic->entries->n_cols() == columns.size() :
                             compressed->entries->n_rows() == rows.size() && compressed->entries->n_cols() == columns.size(),
                             "PETSc sparsity shape must match the global row and column index spaces");
        std::unique_ptr<Matrix, NativeDeleter> candidate(new Matrix());
        if (dynamic)
          candidate->reinit(rows, columns, *dynamic->entries, comm);
        else
          candidate->reinit(rows, columns, *compressed->entries, comm);
        owned_rows = rows;
        owned_columns = columns;
        matrix.swap(candidate);
      }

      void
      update(const std::vector<Index> &rows, const std::vector<Index> &columns,
             const std::vector<double> &values, const bool add)
      {
        state.communicator();
        if ((!columns.empty() && rows.size() > std::numeric_limits<std::size_t>::max() / columns.size()) ||
            values.size() != rows.size() * columns.size() ||
            columns.size() > max_update_count)
          throw std::invalid_argument("PETSc matrix block shape must match its row and column indices");
        check_indices(rows, owned_rows.size());
        check_indices(columns, owned_columns.size());
        check_entries(values);
        if (values.empty())
          return;
        state.begin(add);
        for (std::size_t row = 0; row < rows.size(); ++row)
          {
            const auto entries = values.data() + row * columns.size();
            if (add)
              matrix->add(rows[row], columns.size(), columns.data(), entries, true);
            else
              matrix->set(rows[row], columns.size(), columns.data(), entries, false);
          }
      }

      void compress(const bool add) { state.compress(*native(), add); }
      auto shape() const { return std::pair(native()->m(), native()->n()); }
      auto local_shape() const
      {
        state.communicator();
        return std::pair(owned_rows.n_elements(), owned_columns.n_elements());
      }
      Set rows() const { return native()->locally_owned_range_indices(); }
      Set columns() const { return native()->locally_owned_domain_indices(); }

      double entry(const Index row, const Index column) const
      {
        state.require_local_assembly();
        if (row >= owned_rows.size() || !owned_rows.is_element(row) ||
            column >= owned_columns.size())
          throw nb::index_error("PETSc matrix entry requires a locally owned row and a valid global column");
        return matrix->el(row, column);
      }

      void
      vmult(VectorHandle &destination, const VectorHandle &source) const
      {
        const auto comm = state.communicator();
        const auto dst_comm = destination.state.communicator();
        const auto src_comm = source.state.communicator();
        require_collectively(comm, same_communicator(comm, src_comm) && same_communicator(comm, dst_comm),
                             "PETSc matrix and vectors must have compatible communicators");
        require_collectively(comm, &destination != &source && destination.owned == owned_rows &&
                             source.owned == owned_columns,
                             "PETSc vmult needs distinct vectors on the matrix row and column layouts");
        require_collectively(comm, state.is_assembled() && destination.state.is_assembled() &&
                             source.state.is_assembled(),
                             "compress all pending PETSc updates before matrix-vector multiplication");
        matrix->vmult(*destination.vector, *source.vector);
      }

      void close() { matrix.reset(); state.close(); }

    private:
      Matrix *native() const { state.communicator(); return matrix.get(); }

      DistributedState state;
      std::unique_ptr<Matrix, NativeDeleter> matrix;
      Set owned_rows, owned_columns;
    };
  }
#endif

  void
  register_petsc_mpi(nb::module_ &module)
  {
#ifdef PY_DEALII_WITH_PETSC_MPI
    module.attr("_petsc_mpi_available") = nb::bool_(true);
    module.attr("_petsc_index_bits") = nb::int_(8 * sizeof(PetscInt));
    module.def("_initialize_petsc_mpi", [](const nb::handle comm) { initialize_petsc(comm); });
    module.def("_finalize_petsc_mpi", [](const nb::handle communicator) {
      const auto comm = borrow_mpi_communicator(communicator);
      if (!same_communicator(comm, MPI_COMM_WORLD))
        throw std::invalid_argument("finalize PETSc collectively on MPI.COMM_WORLD");
      finalize_petsc(true);
    });
    module.def("_check_petsc4py_library", &check_optional_petsc_library);

    nb::class_<VectorHandle>(module, "_PETScMPIVector")
      .def(nb::init<const Set &, nb::handle>())
      .def("reinit", &VectorHandle::reinit)
      .def("update", &VectorHandle::update)
      .def("compress", &VectorHandle::compress)
      .def("entry", &VectorHandle::entry)
      .def("local_values", &VectorHandle::local_values)
      .def("l1_norm", &VectorHandle::l1_norm)
      .def("l2_norm", &VectorHandle::l2_norm)
      .def("linfty_norm", &VectorHandle::linfty_norm)
      .def("close", &VectorHandle::close)
      .def_prop_ro("owned", &VectorHandle::ownership)
      .def_prop_ro("size", &VectorHandle::size)
      .def_prop_ro("local_size", &VectorHandle::local_size);

    nb::class_<MatrixHandle>(module, "_PETScMPISparseMatrix")
      .def(nb::init<const Set &, const Set &, nb::handle, nb::handle>())
      .def("reinit", &MatrixHandle::reinit)
      .def("update", &MatrixHandle::update)
      .def("compress", &MatrixHandle::compress)
      .def("entry", &MatrixHandle::entry)
      .def("vmult", &MatrixHandle::vmult)
      .def("close", &MatrixHandle::close)
      .def_prop_ro("shape", &MatrixHandle::shape)
      .def_prop_ro("local_shape", &MatrixHandle::local_shape)
      .def_prop_ro("owned_rows", &MatrixHandle::rows)
      .def_prop_ro("owned_columns", &MatrixHandle::columns);
#else
    module.attr("_petsc_mpi_available") = nb::bool_(false);
    module.attr("_petsc_index_bits") = nb::none();
#endif
  }
}
