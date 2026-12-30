#ifndef PY_DEALII_ASSEMBLY_BINDINGS_TEMPLATES_H
#define PY_DEALII_ASSEMBLY_BINDINGS_TEMPLATES_H

#include <nanobind/nanobind.h>

#include "action/matrix_free_action.h"
#include "assembly/boundary_constraints.h"
#include "assembly/scalar_assembly.h"
#include "discretization/native_types.h"
#include "linear/serial_system.h"

#include <deal.II/base/quadrature.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>

#include <nanobind/stl/array.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>

namespace nb = nanobind;

namespace py_dealii::detail
{
  using namespace assembly;

  template <int dim, int spacedim>
  class AssemblyBindings
  {
    using DofIndex = dealii::types::global_dof_index;
    using Mapping = dealii::Mapping<dim, spacedim>;
    using Dofs = dealii::DoFHandler<dim, spacedim>;
    using DofLayout = DofLayoutHandle<dim, spacedim>;
    using Vector   = dealii::Vector<double>;
    using Constraints = dealii::AffineConstraints<double>;
    using BoundaryValues = assembly::BoundaryConditions<Dofs::space_dimension>;

    struct SparseOperator
    {
      dealii::SparsityPattern       sparsity;
      dealii::SparseMatrix<double> entries;

      SparseOperator(const Dofs &dofs, const Constraints &constraints)
      {
        const auto n = dofs.n_dofs();
        dealii::DynamicSparsityPattern pattern(n, n);
        dealii::DoFTools::make_sparsity_pattern(dofs, pattern, constraints, false);
        sparsity.copy_from(pattern);
        entries.reinit(sparsity);
      }
    };

    struct SystemConstraints
    {
      DofIndex    size;
      Constraints constraints;
      std::shared_ptr<DofLayout> layout;
      std::shared_ptr<const Mapping> mapping;
      std::uint64_t generation;

      void
      validate() const
      {
        layout->native();
        if (layout->layout_generation() != generation)
          throw std::invalid_argument("constraints refer to a stale DoF layout");
      }

      std::shared_ptr<SystemConstraints>
      homogeneous() const
      {
        validate();
        auto result = std::make_shared<SystemConstraints>();
        result->size = size;
        result->layout = layout;
        result->mapping = mapping;
        result->generation = generation;
        result->constraints.copy_from(constraints);
        for (const auto &line : constraints.get_lines())
          result->constraints.set_inhomogeneity(line.index, 0.0);
        result->constraints.close();
        return result;
      }
    };

    static std::vector<double>
    to_list(const Vector &vector)
    {
      return {vector.begin(), vector.end()};
    }

    static Vector
    to_native(const std::vector<double> &values, const DofIndex size)
    {
      if (values.size() != size)
        throw std::invalid_argument("the vector length does not match the layout");
      Vector result(size);
      std::copy(values.begin(), values.end(), result.begin());
      return result;
    }

    static void
    check_index(const DofIndex index, const DofIndex size)
    {
      if (index >= size)
        throw std::out_of_range("the DoF index is out of range");
    }

    using ReportedSlot = std::pair<unsigned int, std::optional<unsigned int>>;
    using InputList = std::vector<std::pair<std::string, unsigned int>>;
    using ComponentInput = std::tuple<std::string, unsigned int, unsigned int>;

    static std::vector<BasisSlot>
    basis_slots(const std::vector<unsigned int> &codes)
    {
      std::vector<BasisSlot> slots;
      for (const auto code : codes)
        {
          if (code > spacedim)
            throw std::invalid_argument("scalar basis slot exceeds the spatial dimension");
          slots.push_back(code == 0 ? BasisSlot::value(0) :
                                      BasisSlot::gradient(0, code - 1));
        }
      return slots;
    }

    static std::vector<BasisSlot>
    basis_slots(const std::vector<ReportedSlot> &reported)
    {
      std::vector<BasisSlot> slots;
      for (const auto &[component, axis] : reported)
        slots.push_back({component, axis});
      return slots;
    }

    static std::vector<ComponentInput>
    component_inputs(const InputList &inputs)
    {
      std::vector<ComponentInput> expanded;
      for (const auto &[source, index] : inputs)
        expanded.emplace_back(source, index, 0);
      return expanded;
    }

    struct LibraryClose
    {
      void
      operator()(void *library) const noexcept
      {
        dlclose(library);
      }
    };

    class KernelForm
    {
    public:
      using Evaluate = int (*)(const double *, double *);
      using Count = unsigned int (*)();
      using Batch = int (*)(int, const unsigned char *, const double *, double *);

      Batch batch() const { return symbol<Batch>("dealii_ufl_batch_v1"); }

      KernelForm(const std::string &path,
                 const unsigned int rank,
                 const std::vector<unsigned int> &test,
                 const std::vector<unsigned int> &trial,
                 const InputList &inputs,
                 std::vector<double> constants,
                 std::vector<std::vector<double>> coefficients)
        : KernelForm(path, {rank, basis_slots(test), basis_slots(trial)},
                     component_inputs(inputs), std::move(constants),
                     std::move(coefficients), false)
      {}

      static std::shared_ptr<KernelForm>
      from_components(const std::string &path,
                      const unsigned int rank,
                      const std::vector<ReportedSlot> &test,
                      const std::vector<ReportedSlot> &trial,
                      const std::vector<ComponentInput> &inputs,
                      std::vector<double> constants,
                      std::vector<std::vector<double>> coefficients)
      {
        return std::shared_ptr<KernelForm>(
          new KernelForm(path, {rank, basis_slots(test), basis_slots(trial)},
                         inputs, std::move(constants), std::move(coefficients),
                         true));
      }

      enum class Source { constant, coordinate, value, gradient };

      struct Input
      {
        Source       source;
        unsigned int index;
        unsigned int component;
        unsigned int axis = 0;
      };

      CellFormLayout                   layout;
      std::vector<Input>               inputs;
      std::vector<double>              constants;
      std::vector<std::vector<double>> coefficients;
      dealii::UpdateFlags              flags = dealii::update_default;
      Evaluate                         point;
      const bool                       component_aware;

    private:
      const std::unique_ptr<void, LibraryClose> library;

      KernelForm(const std::string &path,
                 CellFormLayout layout,
                 const std::vector<ComponentInput> &descriptors,
                 std::vector<double> constants,
                 std::vector<std::vector<double>> coefficients,
                 const bool component_aware)
        : layout(std::move(layout))
        , constants(std::move(constants))
        , coefficients(std::move(coefficients))
        , component_aware(component_aware)
        , library(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL))
      {
        if (!library)
          throw std::runtime_error(std::string("could not load pointwise kernel: ") +
                                   dlerror());
        assembly::detail::validate<spacedim>(this->layout);
        point = symbol<Evaluate>("dealii_ufl_pointwise_v1");
        const auto input_count = symbol<Count>("dealii_ufl_input_count_v1")();
        const auto output_count = symbol<Count>("dealii_ufl_output_count_v1")();
        const auto &form = this->layout;
        const std::size_t expected_outputs = form.rank == 0 ? 1 :
          form.test_slots.size() * (form.rank == 2 ? form.trial_slots.size() : 1);
        if (input_count != descriptors.size() || output_count != expected_outputs)
          throw std::invalid_argument("pointwise kernel buffer sizes do not match the form");

        for (const auto &[source, index, component] : descriptors)
          {
            const Input entry = decode(source, index, component);
            inputs.push_back(entry);
            switch (entry.source)
              {
                case Source::coordinate:
                  flags |= dealii::update_quadrature_points;
                  break;
                case Source::value:
                  flags |= dealii::update_values;
                  break;
                case Source::gradient:
                  flags |= dealii::update_gradients;
                  break;
                case Source::constant:
                  break;
              }
          }
      }

      Input
      decode(const std::string &source, const unsigned int index,
             const unsigned int component) const
      {
        if (source == "coordinate" && index < spacedim && component == 0)
          return {Source::coordinate, index, component};
        if (source == "constant" && index < constants.size() && component == 0)
          return {Source::constant, index, component};
        if (index < coefficients.size())
          {
            if (source == "value")
              return {Source::value, index, component};
            const std::array<std::string_view, 3> derivatives{"dx", "dy", "dz"};
            for (unsigned int axis = 0; axis < spacedim; ++axis)
              if (source == derivatives[axis])
                return {Source::gradient, index, component, axis};
          }
        throw std::invalid_argument("invalid pointwise input source or index");
      }


      template <typename Signature>
      Signature
      symbol(const char *name) const
      {
        dlerror();
        auto *address = dlsym(library.get(), name);
        if (const char *error = dlerror())
          throw std::runtime_error(std::string("pointwise kernel has an incompatible ABI: ") +
                                   error);
        return reinterpret_cast<Signature>(address);
      }
    };

    class KernelEvaluation
    {
    public:
      KernelEvaluation(const KernelForm &form,
                       const Dofs &dofs,
                       const unsigned int n_q_points)
        : form(form)
        , input(form.inputs.size())
        , fields(form.coefficients.size())
      {
        const auto n_components = dofs.get_fe().n_components();
        for (std::size_t i = 0; i < fields.size(); ++i)
          {
            fields[i].values = to_native(form.coefficients[i], dofs.n_dofs());
            fields[i].component.resize(n_components);
          }

        for (std::size_t i = 0; i < form.inputs.size(); ++i)
          {
            const auto &entry = form.inputs[i];
            const auto source = entry.source;
            const auto index = entry.index;
            const auto component = entry.component;
            if (source == Source::constant)
              input[i] = form.constants[index];
            else if (source != Source::coordinate)
              {
                if (component >= n_components)
                  throw std::invalid_argument("coefficient component exceeds element value shape");
                auto &samples = fields[index].component[component];
                if (source == Source::value)
                  samples.values.resize(n_q_points);
                else
                  samples.gradients.resize(n_q_points);
              }
          }
      }

      void
      prepare(const dealii::FEValues<dim, spacedim> &values)
      {
        this->values = &values;
        for (auto &field : fields)
          for (unsigned int component = 0; component < field.component.size();
               ++component)
            {
              auto &samples = field.component[component];
              if (samples.values.empty() && samples.gradients.empty())
                continue;
              const auto &view = values[dealii::FEValuesExtractors::Scalar(component)];
              if (!samples.values.empty())
                view.get_function_values(field.values, samples.values);
              if (!samples.gradients.empty())
                view.get_function_gradients(field.values, samples.gradients);
            }
      }

      int
      operator()(const unsigned int q, double *out)
      {
        for (std::size_t i = 0; i < form.inputs.size(); ++i)
          {
            const auto &[source, index, component, axis] = form.inputs[i];
            switch (source)
              {
                case Source::coordinate:
                  input[i] = values->quadrature_point(q)[index];
                  break;
                case Source::value:
                  input[i] = fields[index].component[component].values[q];
                  break;
                case Source::gradient:
                  input[i] = fields[index].component[component]
                               .gradients[q][axis];
                  break;
                case Source::constant:
                  break;
              }
          }
        return form.point(input.data(), out);
      }

    private:
      using Source = typename KernelForm::Source;

      struct Samples
      {
        std::vector<double>               values;
        std::vector<dealii::Tensor<1, spacedim>> gradients;
      };

      struct Field
      {
        Vector               values;
        std::vector<Samples> component;
      };

      const KernelForm         &form;
      std::vector<double>       input;
      std::vector<Field>        fields;
      const dealii::FEValues<dim, spacedim> *values = nullptr;
    };

    template <int qdim>
    static dealii::Quadrature<qdim>
    checked_rule(const dealii::ReferenceCell<qdim> &integration_cell,
                 const unsigned int n)
    {
      if (n == 0)
        throw std::invalid_argument("quadrature order must be positive");
      return integration_cell.get_gauss_type_quadrature(n);
    }

    using FormResult = std::variant<double, std::vector<double>,
                                    std::shared_ptr<SparseOperator>>;

    static FormResult
    assemble_form(const DofLayout &layout,
                  const Mapping &mapping,
                  const unsigned int quadrature_order,
                  const KernelForm &form)
    {
      const auto &dofs = layout.native();
      const auto &mesh = *layout.triangulation();
      mesh.validate_mapping(mapping);
      const auto quadrature = checked_rule(mesh.native_reference_cell(), quadrature_order);
      const auto rank = form.layout.rank;
      if (!form.component_aware && dofs.get_fe().n_components() != 1)
        throw std::invalid_argument("scalar assembly requires a scalar finite element");
      assembly::detail::validate_components(form.layout, dofs.get_fe().n_components());
      double integral = 0.0;
      Vector vector(rank == 1 ? dofs.n_dofs() : 0);
      std::shared_ptr<SparseOperator> matrix;
      if (rank == 2)
        {
          Constraints empty;
          empty.close();
          matrix = std::make_shared<SparseOperator>(dofs, empty);
        }

      dealii::FEValues<dim, spacedim> values(mapping, dofs.get_fe(), quadrature,
                                basis_update_flags(form.layout) | form.flags);
      KernelEvaluation evaluate(form, dofs, quadrature.size());
      ScalarCellTensor cell_tensor;
      std::vector<DofIndex> indices(dofs.get_fe().n_dofs_per_cell());
      for (const auto &cell : dofs.active_cell_iterators())
        {
          values.reinit(cell);
          evaluate.prepare(values);
          assemble_cell(values, form.layout, evaluate, cell_tensor);
          if (rank == 0)
            integral += cell_tensor.functional;
          else
            {
              cell->get_dof_indices(indices);
              if (rank == 1)
                for (std::size_t i = 0; i < indices.size(); ++i)
                  vector[indices[i]] += cell_tensor.vector[i];
              else
                for (std::size_t i = 0; i < indices.size(); ++i)
                  for (std::size_t j = 0; j < indices.size(); ++j)
                    matrix->entries.add(indices[i], indices[j], cell_tensor.matrix(i, j));
            }
        }

      if (rank == 0)
        return integral;
      if (rank == 1)
        return to_list(vector);
      return matrix;
    }

    static std::shared_ptr<SystemConstraints>
    make_constraints(const std::shared_ptr<DofLayout> &layout,
                     const std::shared_ptr<const Mapping> &mapping,
                     const BoundaryValues &conditions)
    {
      if (!mapping)
        throw std::invalid_argument("a mapping is required to prepare constraints");
      const auto &dofs = layout->native();
      layout->triangulation()->validate_mapping(*mapping);
      auto result = std::make_shared<SystemConstraints>();
      result->size = dofs.n_dofs();
      result->layout = layout;
      result->mapping = mapping;
      result->generation = layout->layout_generation();
      result->constraints = make_boundary_constraints(dofs, *mapping, conditions);
      return result;
    }

    static auto
    assemble_system(const std::shared_ptr<DofLayout> &layout,
                    const std::shared_ptr<const Mapping> &mapping,
                    const unsigned int quadrature_order,
                    const KernelForm &bilinear,
                    const KernelForm &linear,
                    const BoundaryValues &conditions)
    {
      const auto &dofs = layout->native();
      if (dofs.get_fe().n_components() != 1 &&
          (!bilinear.component_aware || !linear.component_aware))
        throw std::invalid_argument("vector assembly requires component-aware kernels");
      if (bilinear.layout.rank != 2 || linear.layout.rank != 1)
        throw std::invalid_argument("A system requires one bilinear and one linear form");
      assembly::detail::validate_components(bilinear.layout, dofs.get_fe().n_components());
      assembly::detail::validate_components(linear.layout, dofs.get_fe().n_components());
      const auto quadrature =
        checked_rule(layout->triangulation()->native_reference_cell(), quadrature_order);
      const auto constraints = make_constraints(layout, mapping, conditions);
      auto matrix = std::make_shared<SparseOperator>(dofs, constraints->constraints);
      Vector rhs(dofs.n_dofs());
      KernelEvaluation evaluate_matrix(bilinear, dofs, quadrature.size());
      KernelEvaluation evaluate_rhs(linear, dofs, quadrature.size());
      dealii::FEValues<dim, spacedim> values(*mapping, dofs.get_fe(), quadrature,
        basis_update_flags(bilinear.layout) | basis_update_flags(linear.layout) |
        bilinear.flags | linear.flags);
      ScalarCellTensor local_matrix, local_rhs;
      std::vector<DofIndex> indices(dofs.get_fe().n_dofs_per_cell());
      for (const auto &cell : dofs.active_cell_iterators())
        {
          values.reinit(cell);
          evaluate_matrix.prepare(values);
          evaluate_rhs.prepare(values);
          assemble_cell(values, bilinear.layout, evaluate_matrix, local_matrix);
          assemble_cell(values, linear.layout, evaluate_rhs, local_rhs);
          cell->get_dof_indices(indices);
          constraints->constraints.distribute_local_to_global(
            local_matrix.matrix, local_rhs.vector, indices, matrix->entries, rhs, true);
        }
      return std::make_tuple(matrix, to_list(rhs), constraints);
    }
    static void
    check_constraints(const DofLayout &layout, const SystemConstraints &constraints)
    {
      constraints.validate();
      if (&layout != constraints.layout.get())
        throw std::invalid_argument("constraints belong to another DoF handler");
    }

    static std::vector<double>
    apply_constraints(const SystemConstraints &constraints,
                      const std::vector<double> &state)
    {
      constraints.validate();
      auto result = to_native(state, constraints.size);
      constraints.constraints.distribute(result);
      return to_list(result);
    }

    static std::vector<double>
    update_constraints(const SystemConstraints &constraints,
                       const std::vector<double> &state,
                       const std::vector<double> &increment,
                       const double step)
    {
      if (!std::isfinite(step))
        throw std::invalid_argument("the update step must be finite");
      const auto homogeneous = constraints.homogeneous();
      auto result = to_native(state, constraints.size);
      auto direction = to_native(increment, constraints.size);
      homogeneous->constraints.distribute(direction);
      result.add(step, direction);
      constraints.constraints.distribute(result);
      return to_list(result);
    }

    static FormResult
    assemble_constrained(const DofLayout &layout,
                         const Mapping &mapping,
                         const unsigned int quadrature_order,
                         const KernelForm &form,
                         const SystemConstraints &constraints,
                         const unsigned int rank)
    {
      check_constraints(layout, constraints);
      if (form.layout.rank != rank)
        throw std::invalid_argument("unexpected constrained form rank");
      const auto &dofs = layout.native();
      const auto &mesh = *layout.triangulation();
      mesh.validate_mapping(mapping);
      if (!form.component_aware && dofs.get_fe().n_components() != 1)
        throw std::invalid_argument("vector assembly requires component-aware kernels");
      assembly::detail::validate_components(form.layout, dofs.get_fe().n_components());
      const auto quadrature = checked_rule(mesh.native_reference_cell(), quadrature_order);
      const auto homogeneous = constraints.homogeneous();
      const auto &increments = homogeneous->constraints;
      Vector residual(rank == 1 ? dofs.n_dofs() : 0);
      std::shared_ptr<SparseOperator> matrix;
      if (rank == 2)
        matrix = std::make_shared<SparseOperator>(dofs, increments);
      dealii::FEValues<dim, spacedim> values(mapping, dofs.get_fe(), quadrature,
                                basis_update_flags(form.layout) | form.flags);
      KernelEvaluation evaluate(form, dofs, quadrature.size());
      ScalarCellTensor tensor;
      std::vector<DofIndex> indices(dofs.get_fe().n_dofs_per_cell());
      for (const auto &cell : dofs.active_cell_iterators())
        {
          values.reinit(cell);
          evaluate.prepare(values);
          assemble_cell(values, form.layout, evaluate, tensor);
          cell->get_dof_indices(indices);
          if (rank == 1)
            increments.distribute_local_to_global(tensor.vector, indices, residual);
          else
            increments.distribute_local_to_global(tensor.matrix, indices, matrix->entries);
        }
      if (rank == 1)
        {
          increments.set_zero(residual);
          return to_list(residual);
        }
      return matrix;
    }

#include "action_adapter.inc"

    static const char *
    termination_name(const linear::LinearTermination termination)
    {
      switch (termination)
        {
          case linear::LinearTermination::solved:
            return "solved";
          case linear::LinearTermination::backend_unavailable:
            return "backend_unavailable";
          case linear::LinearTermination::factorization_failed:
            return "factorization_failed";
          case linear::LinearTermination::solve_failed:
            return "solve_failed";
          case linear::LinearTermination::non_finite_result:
            return "non_finite_result";
        }
      throw std::logic_error("unknown linear termination status");
    }

    static std::tuple<std::string, std::vector<double>, std::optional<double>, std::string>
    solve_assembled(const SparseOperator &matrix,
                    const std::vector<double> &rhs,
                    const SystemConstraints &constraints,
                    const std::string &backend)
    {
      constraints.validate();
      if (constraints.size != matrix.entries.m())
        throw std::invalid_argument("the constraints and matrix sizes differ");
      Vector solution;
      const auto native_rhs = to_native(rhs, matrix.entries.m());
      try
        {
          const auto report = linear::solve_serial(matrix.entries, native_rhs,
                                                   constraints.constraints,
                                                   backend, solution);
          return {termination_name(report.termination), to_list(solution),
                  report.residual_norm, ""};
        }
      catch (const linear::LinearSolveError &error)
        {
          return {termination_name(error.report.termination), {},
                  error.report.residual_norm, error.what()};
        }
    }

  public:
    static void
    register_types(nb::module_ &module)
    {
      using namespace nb::literals;
      nb::class_<KernelForm>(module, "KernelForm")
        .def_prop_ro("dim", [](const KernelForm &) { return dim; })
        .def_prop_ro("spacedim", [](const KernelForm &) { return spacedim; })
        .def(nb::init<const std::string &, unsigned int,
                      const std::vector<unsigned int> &, const std::vector<unsigned int> &,
                      InputList, std::vector<double>, std::vector<std::vector<double>>>(),
             "path"_a, "rank"_a, "test_slots"_a, "trial_slots"_a, "inputs"_a,
             "constants"_a = std::vector<double>{},
             "coefficients"_a = std::vector<std::vector<double>>{})
        .def_static("from_components", &KernelForm::from_components,
                    "path"_a, "rank"_a, "test_slots"_a, "trial_slots"_a, "inputs"_a,
                    "constants"_a = std::vector<double>{},
                    "coefficients"_a = std::vector<std::vector<double>>{});
      nb::class_<SparseOperator>(module, "SparseMatrix")
        .def_prop_ro("dim", [](const SparseOperator &) { return dim; })
        .def_prop_ro("spacedim", [](const SparseOperator &) { return spacedim; })
        .def_prop_ro("shape", [](const SparseOperator &matrix) {
          return std::make_tuple(matrix.entries.m(), matrix.entries.n());
        })
        .def("el", [](const SparseOperator &matrix, DofIndex i, DofIndex j) {
          check_index(i, matrix.entries.m());
          check_index(j, matrix.entries.n());
          return matrix.entries.el(i, j);
        })
        .def("vmult", [](const SparseOperator &matrix, const std::vector<double> &src) {
          const auto values = to_native(src, matrix.entries.n());
          Vector result(matrix.entries.m());
          matrix.entries.vmult(result, values);
          return to_list(result);
        });
      nb::class_<SystemConstraints>(module, "AffineConstraints")
        .def_prop_ro("dim", [](const SystemConstraints &) { return dim; })
        .def_prop_ro("spacedim", [](const SystemConstraints &) { return spacedim; })
        .def_prop_ro("_mapping", [](const SystemConstraints &system) { return system.mapping; })
        .def("is_constrained", [](const SystemConstraints &system, DofIndex i) {
          system.validate();
          check_index(i, system.size);
          return system.constraints.is_constrained(i);
        })
        .def("inhomogeneity", [](const SystemConstraints &system, DofIndex i) {
          system.validate();
          check_index(i, system.size);
          return system.constraints.get_inhomogeneity(i);
        })
        .def("distribute", &apply_constraints, "values"_a)
        .def("homogeneous", &SystemConstraints::homogeneous);
      module.def("prepare_constraints", &make_constraints, "layout"_a, "mapping"_a, "bcs"_a);
      if constexpr (dim == 2 && spacedim == 2)
        module.def("apply_matrix_free", &apply_matrix_free, "layout"_a, "mapping"_a,
                   "quadrature_points_per_axis"_a, "form"_a, "constraints"_a,
                   "direction_index"_a, "direction"_a);
      module.def("apply_constraints", &apply_constraints, "constraints"_a, "values"_a);
      module.def("update_constraints", &update_constraints, "constraints"_a,
                 "state"_a, "increment"_a, "step"_a = 1.0);
      if constexpr (dim == 2 && spacedim == 2)
        {
          module.def("assemble_residual", [](const DofLayout &layout, const Mapping &mapping,
                     unsigned int n, const KernelForm &form, const SystemConstraints &constraints) {
            return assemble_constrained(layout, mapping, n, form, constraints, 1);
          }, "layout"_a, "mapping"_a, "quadrature_points_per_axis"_a, "form"_a, "constraints"_a);
          module.def("assemble_tangent", [](const DofLayout &layout, const Mapping &mapping,
                     unsigned int n, const KernelForm &form, const SystemConstraints &constraints) {
            return assemble_constrained(layout, mapping, n, form, constraints, 2);
          }, "layout"_a, "mapping"_a, "quadrature_points_per_axis"_a, "form"_a, "constraints"_a);
        }
      module.def("assemble_form", &assemble_form, "layout"_a, "mapping"_a,
                 "quadrature_points_per_axis"_a, "form"_a);
      module.def("assemble_system", &assemble_system, "layout"_a, "mapping"_a,
                 "quadrature_points_per_axis"_a, "bilinear"_a, "linear"_a, "bcs"_a);
      module.def("solve_serial", &solve_assembled, "matrix"_a, "rhs"_a,
                 "constraints"_a, "backend"_a);
    }
  };
} // namespace py_dealii::detail

#endif
