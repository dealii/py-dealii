#include "assembly/system_constraints.h"
#include "discretization/multigrid_transfer.h"
#include "discretization/sparsity_patterns.h"

#include <deal.II/multigrid/mg_constrained_dofs.h>
#include <deal.II/multigrid/mg_tools.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/shared_ptr.h>

namespace py_dealii
{
  namespace nb = nanobind;

  namespace
  {
    using ConstraintState = assembly::LayoutConstraints<DofLayout, 2>;
    using DofIndex = dealii::types::global_dof_index;

    class MGConstraints
    {
      dealii::MGConstrainedDoFs constraints;
      std::shared_ptr<DofLayout> layout;
      std::uint64_t generation = 0;

      void validate() const
      {
        if (!layout)
          throw std::invalid_argument("initialize multigrid constraints first");
        if (layout->mg_generation() != generation)
          throw std::invalid_argument("multigrid constraints refer to a stale level layout");
      }

      unsigned int checked_level(const std::int64_t level) const
      {
        validate();
        return layout->checked_mg_level(level);
      }

    public:
      void initialize(const std::shared_ptr<DofLayout> &owner)
      {
        const auto revision = owner->mg_generation();
        dealii::MGConstrainedDoFs candidate;
        candidate.initialize(owner->native());
        constraints = std::move(candidate);
        layout = owner;
        generation = revision;
      }

      void clear()
      {
        constraints.clear();
        layout.reset();
      }

      const dealii::MGConstrainedDoFs &native(const DofLayout &owner) const
      {
        validate();
        if (layout.get() != &owner)
          throw std::invalid_argument("multigrid constraints belong to another DoF handler");
        return constraints;
      }

      void make_zero_boundary_constraints(const DofLayout &owner,
                                          const std::set<dealii::types::boundary_id> &ids)
      {
        native(owner);
        if (ids.count(dealii::numbers::internal_face_boundary_id))
          throw std::invalid_argument("invalid boundary ID");
        constraints.make_zero_boundary_constraints(owner.native(), ids);
      }

      dealii::IndexSet get_refinement_edge_indices(const std::int64_t level) const
      {
        return constraints.get_refinement_edge_indices(checked_level(level));
      }

      dealii::IndexSet get_boundary_indices(const std::int64_t level) const
      {
        const unsigned int number = checked_level(level);
        if (constraints.have_boundary_indices())
          return constraints.get_boundary_indices(number);
        return dealii::IndexSet(layout->native().n_dofs(number));
      }

      bool is_interface_matrix_entry(const std::int64_t level,
                                     const DofIndex i, const DofIndex j) const
      {
        const unsigned int number = checked_level(level);
        const auto size = layout->native().n_dofs(number);
        if (i >= size || j >= size)
          throw std::out_of_range("multigrid DoF index is out of range");
        return constraints.is_interface_matrix_entry(number, i, j);
      }

      std::shared_ptr<ConstraintState> level_constraints(const std::int64_t level) const
      {
        const unsigned int number = checked_level(level);
        auto result = std::make_shared<ConstraintState>();
        result->layout = layout;
        result->generation = layout->layout_generation();
        result->mg_generation = generation;
        result->mg_level = number;
        result->size = layout->native().n_dofs(number);
        auto indices = get_boundary_indices(number);
        indices.add_indices(constraints.get_refinement_edge_indices(number));
        for (const auto i : indices)
          result->constraints.add_line(i);
        result->constraints.close();
        result->closed = true;
        return result;
      }
    };

    void make_level_pattern(const std::shared_ptr<DofLayout> &owner,
                            const MGConstraints *constraints,
                            DynamicPattern &output, const std::int64_t level)
    {
      const auto number = owner->checked_mg_level(level);
      const auto epoch = owner->mg_generation();
      const auto &dofs = owner->native();
      const auto size = dofs.n_dofs(number);
      if (output.entries->n_rows() != size || output.entries->n_cols() != size)
        throw std::invalid_argument("dynamic sparsity pattern shape must match the level DoF count");
      if (output.layout &&
          (output.layout != owner || output.mg_level != number || output.mg_generation != epoch))
        throw std::invalid_argument("dynamic sparsity pattern belongs to a different index space");
      DynamicPattern candidate(size, size);
      if (constraints)
        dealii::MGTools::make_interface_sparsity_pattern(
          dofs, constraints->native(*owner), *candidate.entries, number);
      else
        dealii::MGTools::make_sparsity_pattern(dofs, *candidate.entries, number);
      candidate.layout = owner;
      candidate.generation = owner->layout_generation();
      candidate.mg_level = number;
      candidate.mg_generation = epoch;
      output = std::move(candidate);
    }
  }

  void register_multigrid_constraints(nb::module_ &module)
  {
    using namespace nb::literals;
    nb::class_<MGConstraints>(module, "_MGConstrainedDoFs")
      .def(nb::init<>())
      .def("initialize", &MGConstraints::initialize)
      .def("clear", &MGConstraints::clear)
      .def("make_zero_boundary_constraints", &MGConstraints::make_zero_boundary_constraints)
      .def("get_refinement_edge_indices", &MGConstraints::get_refinement_edge_indices)
      .def("get_boundary_indices", &MGConstraints::get_boundary_indices)
      .def("is_interface_matrix_entry", &MGConstraints::is_interface_matrix_entry)
      .def("level_constraints", &MGConstraints::level_constraints);
    module.def("_make_mg_sparsity_pattern", &make_level_pattern,
               "layout"_a, "constraints"_a.none(), "pattern"_a, "level"_a);
    register_multigrid_transfer(module);
    module.def("_build_mg_transfer",
               [](const std::shared_ptr<DofLayout> &owner, const MGConstraints &constraints) {
                 return std::make_shared<MGTransferState>(owner, constraints.native(*owner));
               }, "layout"_a, "constraints"_a);
  }
}
