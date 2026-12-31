#ifndef PY_DEALII_WORKSTREAM_SYSTEM_H
#define PY_DEALII_WORKSTREAM_SYSTEM_H

#include "assembly/global_cell_integrals.h"
#include "assembly/system_constraints.h"

#include <deal.II/base/work_stream.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <tuple>

namespace py_dealii::assembly
{
  template <int dim, int spacedim, typename KernelForm, typename Layout>
  auto
  assemble_workstream_system(
    const std::shared_ptr<Layout> &layout,
    const std::shared_ptr<LayoutConstraints<Layout, dim, spacedim>> &constraints,
    const typename GlobalCellIntegrals<dim, spacedim, KernelForm>::VolumeRules &volume,
    const typename GlobalCellIntegrals<dim, spacedim, KernelForm>::ExteriorRules &exterior)
  {
    using Integrals = GlobalCellIntegrals<dim, spacedim, KernelForm>;
    using Iterator = typename dealii::DoFHandler<dim, spacedim>::active_cell_iterator;
    using Index = dealii::types::global_dof_index;
    using Vector = dealii::Vector<double>;

    struct Scratch
    {
      std::unique_ptr<Integrals> integrals;
      Scratch() = default;
      // WorkStream clones the prototype for each scratch slot. Each instance
      // lazily builds its own mutable FEValues and point evaluator state.
      Scratch(const Scratch &) {}
    };

    struct Copy
    {
      dealii::FullMatrix<double> matrix;
      Vector rhs;
      std::vector<Index> indices;
      bool ready = false;
    };

    const auto &dofs = layout->native();
    const auto n = dofs.get_fe().n_dofs_per_cell();
    const auto &mapping = *constraints->mapping;
    auto matrix = std::make_shared<SparseOperator<Layout>>(layout, constraints->constraints);
    Vector rhs(dofs.n_dofs());

    std::atomic<bool> failed = false;
    std::mutex failure_mutex;
    std::exception_ptr failure;
    const auto record_failure = [&] {
      const std::lock_guard lock(failure_mutex);
      if (!failed.load())
        {
          failure = std::current_exception();
          failed.store(true);
        }
    };
    const auto finite = [](const double value) { return std::isfinite(value); };
    const auto worker = [&](const Iterator &cell, Scratch &scratch, Copy &copy) {
      copy.ready = false;
      if (failed.load())
        return;
      try
        {
          if (!scratch.integrals)
            scratch.integrals =
              std::make_unique<Integrals>(dofs, mapping, std::vector<unsigned int>{2, 1},
                                          volume, exterior);
          const auto &local = scratch.integrals->assemble(cell);
          copy.matrix = local[0].matrix;
          copy.rhs = local[1].vector;
          cell->get_dof_indices(copy.indices);
          if (!std::all_of(copy.matrix.begin(), copy.matrix.end(),
                           [&](const auto &entry) { return finite(entry.value()); }) ||
              !std::all_of(copy.rhs.begin(), copy.rhs.end(), finite))
            throw std::overflow_error("WorkStream assembly produced a non-finite local tensor");
          copy.ready = true;
        }
      catch (...)
        {
          record_failure();
        }
    };
    // deal.II runs one copier at a time in input order for uncolored traversal.
    const auto copier = [&](const Copy &copy) {
      if (!copy.ready || failed.load())
        return;
      try
        {
          scatter_constrained(constraints->constraints, copy.matrix, copy.rhs,
                              copy.indices, matrix->entries, rhs);
        }
      catch (...)
        {
          record_failure();
        }
    };

    const Copy sample{dealii::FullMatrix<double>(n, n), Vector(n), std::vector<Index>(n)};
    dealii::WorkStream::run(Iterator(dofs.begin_active()), Iterator(dofs.end()),
                           worker, copier, Scratch{}, sample);
    if (failure)
      std::rethrow_exception(failure);
    for (const auto &entry : matrix->entries)
      if (!finite(entry.value()))
        throw std::overflow_error("WorkStream assembly produced a non-finite matrix");
    if (!std::all_of(rhs.begin(), rhs.end(), finite))
      throw std::overflow_error("WorkStream assembly produced a non-finite RHS");
    return std::make_tuple(std::move(matrix), std::vector<double>(rhs.begin(), rhs.end()),
                           constraints);
  }
} // namespace py_dealii::assembly

#endif
