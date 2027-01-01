#ifndef PY_DEALII_ASSEMBLY_BINDINGS_TEMPLATES_H
#define PY_DEALII_ASSEMBLY_BINDINGS_TEMPLATES_H

#include <nanobind/nanobind.h>

#include "local_cell_assembly.h"

#include "action/matrix_free_action.h"
#include "assembly/affine_constraints_bindings.h"
#include "assembly/matrix_tools_bindings.h"
#include "assembly/boundary_values_bindings.h"
#include "assembly/vector_boundary_trace.h"
#include "assembly/field_mapping.h"
#include "assembly/interior_facet_integrals.h"
#include "assembly/global_cell_integrals.h"
#include "assembly/interior_facet_integrals.h"
#include "assembly/signed_cell_functionals.h"
#include "assembly/scalar_assembly.h"
#include "assembly/sparse_matrix_bindings.h"
#include "assembly/system_constraints.h"
#include "linear/block_ssor_layout.h"
#include "discretization/native_types.h"
#include "linear/serial_system.h"

#include <deal.II/base/quadrature.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/mapping.h>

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
#include <string>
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
    using Mesh = TriangulationHandle<dim, spacedim>;
    using Vector   = dealii::Vector<double>;
    using Constraints = dealii::AffineConstraints<double>;
    using BoundaryValues = assembly::BoundaryConditions<Dofs::space_dimension>;

    using SparseOperator = assembly::SparseOperator<DofLayout>;
    using SystemConstraints = assembly::LayoutConstraints<DofLayout, dim, spacedim>;

    static constexpr const char *algebra_backend = "dealii";

    static void
    require_algebra_backend(const std::string &backend)
    {
      if (backend != algebra_backend)
        throw std::invalid_argument("Unsupported algebra backend '" + backend +
                                    "'. Select backend='dealii' for serial storage.");
    }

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
      using CoefficientLayout = std::pair<std::shared_ptr<const DofLayout>, std::uint64_t>;

      Batch batch() const { return symbol<Batch>("dealii_ufl_batch_v1"); }

      KernelForm(const std::string &path,
                 const unsigned int rank,
                 const std::vector<unsigned int> &test,
                 const std::vector<unsigned int> &trial,
                 const InputList &inputs,
                 std::vector<double> constants,
                 std::vector<std::vector<double>> coefficients,
                 std::vector<CoefficientLayout> coefficient_layouts)
        : KernelForm(path, {rank, basis_slots(test), basis_slots(trial)},
                     component_inputs(inputs), std::move(constants),
                     std::move(coefficients), std::move(coefficient_layouts), false)
      {}

      static std::shared_ptr<KernelForm>
      from_components(const std::string &path,
                      const unsigned int rank,
                      const std::vector<ReportedSlot> &test,
                      const std::vector<ReportedSlot> &trial,
                      const std::vector<ComponentInput> &inputs,
                      std::vector<double> constants,
                      std::vector<std::vector<double>> coefficients,
                      std::vector<CoefficientLayout> coefficient_layouts)
      {
        return std::shared_ptr<KernelForm>(
          new KernelForm(path, {rank, basis_slots(test), basis_slots(trial)},
                         inputs, std::move(constants), std::move(coefficients),
                         std::move(coefficient_layouts), true));
      }

      static std::shared_ptr<KernelForm>
      from_interior(const std::string &path,
                    const unsigned int rank,
                    const std::vector<std::pair<unsigned int, unsigned int>> &test,
                    const std::vector<std::pair<unsigned int, unsigned int>> &trial,
                    const std::vector<ComponentInput> &descriptors,
                    std::vector<double> constants,
                    std::vector<std::vector<double>> coefficients,
                    std::vector<CoefficientLayout> coefficient_layouts)
      {
        const auto split_slots = [](const auto &slots, auto &sides) {
          std::vector<unsigned int> codes;
          for (const auto &[code, side] : slots)
            {
              if (side > 1)
                throw std::invalid_argument("an interior facet basis slot requires a side");
              sides.push_back(side);
              codes.push_back(code);
            }
          return basis_slots(codes);
        };
        std::vector<unsigned int> test_sides, trial_sides, input_sides;
        auto test_slots = split_slots(test, test_sides);
        auto trial_slots = split_slots(trial, trial_sides);
        std::vector<ComponentInput> inputs;
        for (const auto &[source, index, side] : descriptors)
          {
            const bool global = source == "constant" || source == "coordinate";
            if ((global ? side != 2 : side > 1) || source == "cell_diameter" ||
                (source.size() == 3 && source[0] == 'd'))
              throw std::invalid_argument("invalid source or side in interior facet input");
            input_sides.push_back(side);
            inputs.emplace_back(source, index, 0);
          }
        auto form = std::shared_ptr<KernelForm>(
          new KernelForm(path, {rank, std::move(test_slots), std::move(trial_slots)},
                         inputs, std::move(constants), std::move(coefficients),
                         std::move(coefficient_layouts), false));
        form->interior = true;
        form->test_sides = std::move(test_sides);
        form->trial_sides = std::move(trial_sides);
        form->input_sides = std::move(input_sides);
        return form;
      }

      enum class Source { constant, coordinate, normal, cell_diameter, value, gradient, hessian };

      struct Input
      {
        Source       source;
        unsigned int index;
        unsigned int component;
        unsigned int axis = 0;
        unsigned int second_axis = 0;
      };

      CellFormLayout                   layout;
      std::vector<Input>               inputs;
      std::vector<double>              constants;
      std::vector<std::vector<double>> coefficients;
      std::vector<CoefficientLayout>   coefficient_layouts;
      dealii::UpdateFlags              flags = dealii::update_default;
      Evaluate                         point;
      const bool                       component_aware;
      bool                             interior = false;
      std::vector<unsigned int>        test_sides, trial_sides, input_sides;

    private:
      const std::unique_ptr<void, LibraryClose> library;

      KernelForm(const std::string &path,
                 CellFormLayout layout,
                 const std::vector<ComponentInput> &descriptors,
                 std::vector<double> constants,
                 std::vector<std::vector<double>> coefficients,
                 std::vector<CoefficientLayout> coefficient_layouts,
                 const bool component_aware)
        : layout(std::move(layout))
        , constants(std::move(constants))
        , coefficients(std::move(coefficients))
        , coefficient_layouts(std::move(coefficient_layouts))
        , component_aware(component_aware)
        , library(dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL))
      {
        if (!library)
          throw std::runtime_error(std::string("could not load pointwise kernel: ") +
                                   dlerror());
        assembly::detail::validate<spacedim>(this->layout);
        if (!this->coefficient_layouts.empty() &&
            this->coefficient_layouts.size() != this->coefficients.size())
          throw std::invalid_argument("coefficient layout metadata must match the coefficient vectors");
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
                case Source::normal:
                  flags |= dealii::update_normal_vectors;
                  break;
                case Source::value:
                  flags |= dealii::update_values;
                  break;
                case Source::gradient:
                  flags |= dealii::update_gradients;
                  break;
                case Source::hessian:
                  flags |= dealii::update_hessians;
                  break;
                case Source::constant:
                case Source::cell_diameter:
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
        if (source == "normal" && index < spacedim && component == 0)
          return {Source::normal, index, component};
        if (source == "cell_diameter" && index == 0 && component == 0)
          return {Source::cell_diameter, index, component};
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
            if (source.size() == 3 && source[0] == 'd' && layout.rank == 0 && component == 0)
              {
                constexpr std::string_view axes{"xyz"};
                const auto axis = axes.find(source[1]);
                const auto second_axis = axes.find(source[2]);
                if (axis < spacedim && second_axis < spacedim)
                  return {Source::hessian, index, component, static_cast<unsigned int>(axis),
                          static_cast<unsigned int>(second_axis)};
              }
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

    using InteriorIntegrals = GroupedInteriorIntegrals<dim, KernelForm>;

    using CellKernel = KernelEvaluation<dim, spacedim, KernelForm>;

    using FormResult = std::variant<double, std::vector<double>,
                                    std::shared_ptr<SparseOperator>>;

    // Keep the native Gauss-order argument for existing low-level callers.
    using CellRule = std::variant<unsigned int, QuadratureRule>;

    static dealii::Quadrature<dim>
    resolve_cell_rule(const dealii::ReferenceCell<dim> &entity, const CellRule &rule)
    {
      if (const auto *order = std::get_if<unsigned int>(&rule))
        return checked_rule(entity, *order);
      return resolve_quadrature(entity, std::get<QuadratureRule>(rule));
    }

    template <typename Evaluate>
    static FormResult
    assemble_raw(const std::shared_ptr<DofLayout> &layout,
                 const unsigned int rank,
                 Evaluate &&evaluate,
                 const bool has_interior_integrals = false,
                 InteriorIntegrals *interior = nullptr)
    {
      const auto &dofs = layout->native();
      double integral = 0.0;
      Vector vector(rank == 1 ? dofs.n_dofs() : 0);
      std::shared_ptr<SparseOperator> matrix;
      if (rank == 2)
        {
          Constraints empty;
          empty.close();
          matrix = std::make_shared<SparseOperator>(layout, empty, BoundaryTreatment::raw,
                                                    has_interior_integrals);
        }

      const auto scatter = [&](const CellTensor &tensor, const auto &indices) {
        if (rank == 0)
          integral += tensor.functional;
        else if (rank == 1)
          for (std::size_t i = 0; i < indices.size(); ++i)
            vector[indices[i]] += tensor.vector[i];
        else
          for (std::size_t i = 0; i < indices.size(); ++i)
            for (std::size_t j = 0; j < indices.size(); ++j)
              matrix->entries.add(indices[i], indices[j], tensor.matrix(i, j));
      };
      std::vector<DofIndex> indices(dofs.get_fe().n_dofs_per_cell());
      for (const auto &cell : dofs.active_cell_iterators())
        {
          if (rank != 0)
            cell->get_dof_indices(indices);
          scatter(evaluate(cell), indices);
        }
      if constexpr (dim == 2 && spacedim == 2)
        if (interior)
          {
            InteriorFaces<dim> faces(dofs);
            while (const auto face = faces.next())
              {
                const auto &tensors = interior->assemble(*face);
                scatter(tensors[0], interior->indices());
              }
          }

      if (rank == 0)
        return integral;
      if (rank == 1)
        return to_list(vector);
      return matrix;
    }

    static std::shared_ptr<SystemConstraints>
    snapshot_assembly_constraints(const std::shared_ptr<DofLayout> &layout,
                                  const std::shared_ptr<const Mapping> &mapping,
                                  const std::shared_ptr<SystemConstraints> &source)
    {
      if (!source || !mapping)
        throw std::invalid_argument("explicit assembly requires constraints and a mapping");
      source->validate_for(*layout);
      validate_field_mapping(*layout, *mapping);
      if (source->geometry_mapping && source->geometry_mapping.get() != mapping.get())
        throw std::invalid_argument("geometry-dependent constraints must use the assembly mapping");
      if (source->system_owned && source->mapping.get() == mapping.get())
        return source;

      auto snapshot = source->system_snapshot();
      snapshot->mapping = mapping;
      return snapshot;
    }

    static std::shared_ptr<SystemConstraints>
    prepare_assembly_constraints(const std::shared_ptr<DofLayout> &layout,
                                 const std::shared_ptr<const Mapping> &mapping,
                                 const BoundaryValues &conditions,
                                 const std::shared_ptr<SystemConstraints> &supplied,
                                 const bool sampled_geometry)
    {
      if (supplied)
        {
          if (!conditions.empty())
            throw std::invalid_argument(
              "explicit constraints replace bcs; populate them before assembly");
          return snapshot_assembly_constraints(layout, mapping, supplied);
        }
      auto constraints = SystemConstraints::prepare_with_mapping(
        layout, mapping, conditions, /*allow_curved=*/true, sampled_geometry);
      constraints->system_owned = true;
      return constraints;
    }

    template <typename Evaluate>
    static auto
    assemble_joint(const std::shared_ptr<DofLayout> &layout,
                   const std::shared_ptr<SystemConstraints> &constraints,
                   Evaluate &&evaluate,
                   const bool has_interior_integrals = false,
                   InteriorIntegrals *interior = nullptr)
    {
      const auto &dofs = layout->native();
      auto matrix = std::make_shared<SparseOperator>(layout, constraints->constraints,
                                                     BoundaryTreatment::constrained,
                                                     has_interior_integrals);
      Vector rhs(dofs.n_dofs());
      std::vector<DofIndex> indices(dofs.get_fe().n_dofs_per_cell());
      for (const auto &cell : dofs.active_cell_iterators())
        {
          const auto [local_matrix, local_rhs] = evaluate(cell);
          cell->get_dof_indices(indices);
          scatter_constrained(constraints->constraints, local_matrix.matrix, local_rhs.vector,
                              indices, matrix->entries, rhs);
        }
      if constexpr (dim == 2 && spacedim == 2)
        if (interior)
          {
            InteriorFaces<dim> faces(dofs);
            while (const auto face = faces.next())
              {
                const auto &tensors = interior->assemble(*face);
                scatter_constrained(constraints->constraints, tensors[0].matrix, tensors[1].vector,
                                    interior->indices(), matrix->entries, rhs);
              }
          }
      return std::make_tuple(matrix, to_list(rhs), constraints);
    }

    static FormResult
    assemble_form(const std::shared_ptr<DofLayout> &layout,
                  const Mapping &mapping,
                  const CellRule &rule,
                  const KernelForm &form)
    {
      const auto &dofs = layout->native();
      const auto &mesh = *layout->triangulation();
      const bool needs_hessians = form.flags & dealii::update_hessians;
      if (needs_hessians)
        mesh.validate_mapping(mapping);
      else
        validate_field_mapping(*layout, mapping);
      const auto quadrature = resolve_cell_rule(mesh.native_reference_cell(), rule);
      const auto rank = form.layout.rank;
      if (!form.component_aware && dofs.get_fe().n_components() != 1)
        throw std::invalid_argument("scalar assembly requires a scalar finite element");
      assembly::detail::validate_components(form.layout, dofs.get_fe().n_components());
      CellKernel evaluate(form, dofs, needs_hessians && mesh.has_affine_cells());
      dealii::FEValues<dim, spacedim> values(mapping, dofs.get_fe(), quadrature,
                                             CellKernel::cell_update_flags(form));
      return assemble_raw(layout, rank, [&](const auto &cell) -> const CellTensor & {
        values.reinit(cell);
        return evaluate.assemble(values);
      });
    }

    static auto
    assemble_system(const std::shared_ptr<DofLayout> &layout,
                    const std::shared_ptr<const Mapping> &mapping,
                    const CellRule &rule,
                    const KernelForm &bilinear,
                    const KernelForm &linear,
                    const BoundaryValues &conditions,
                    const std::shared_ptr<SystemConstraints> &supplied,
                    const bool sampled_geometry)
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
        resolve_cell_rule(layout->triangulation()->native_reference_cell(), rule);
      const auto constraints =
        prepare_assembly_constraints(layout, mapping, conditions, supplied, sampled_geometry);
      CellKernel evaluate_matrix(bilinear, dofs);
      CellKernel evaluate_rhs(linear, dofs);
      dealii::FEValues<dim, spacedim> values(*mapping, dofs.get_fe(), quadrature,
        CellKernel::cell_update_flags(bilinear) | CellKernel::cell_update_flags(linear));
      return assemble_joint(layout, constraints, [&](const auto &cell) {
        values.reinit(cell);
        return std::pair<const CellTensor &, const CellTensor &>(
          evaluate_matrix.assemble(values), evaluate_rhs.assemble(values));
      });
    }

    using GroupedIntegrals = GlobalCellIntegrals<dim, spacedim, KernelForm>;
    using InteriorFunctionals = GroupedInteriorIntegrals<dim, KernelForm>;

    static std::vector<double>
    assemble_cell_functionals(const Mesh &mesh,
                              const std::shared_ptr<DofLayout> &layout,
                              const Mapping &mapping,
                              typename GroupedIntegrals::VolumeRules volume,
                              typename InteriorFunctionals::Rules interior)
    {
      const auto &tria = mesh.native();
      std::vector<double> contributions(tria.n_active_cells(), 0.);
      const auto accumulate = [&](const auto &cells, const Dofs *dofs,
                                  const dealii::FiniteElement<dim, spacedim> &element,
                                  const bool affine_hessians) {
        GroupedIntegrals evaluate_volume(dofs, mapping, element, {0},
                                        std::move(volume), {}, affine_hessians);
        for (const auto &cell : cells.active_cell_iterators())
          contributions.at(cell->active_cell_index()) = evaluate_volume.assemble(cell)[0].functional;
        if (!interior.empty())
          {
            InteriorFunctionals evaluate_faces(dofs, mapping, element, {0}, std::move(interior));
            add_interior_functionals<dim>(cells, evaluate_faces, contributions);
          }
      };
      if (!layout)
        {
          mesh.validate_mapping_compatibility(mapping);
          const dealii::FE_Nothing<dim, spacedim> element(mesh.native_reference_cell());
          accumulate(tria, nullptr, element, false);
          return contributions;
        }

      if (layout->triangulation().get() != &mesh)
        throw std::invalid_argument("the coefficient layout belongs to a different triangulation");
      const bool needs_hessians = GroupedIntegrals::needs_hessian_samples(volume);
      if (needs_hessians)
        mesh.validate_mapping(mapping);
      else
        validate_field_mapping(*layout, mapping);
      const auto &dofs = layout->native();
      accumulate(dofs, &dofs, dofs.get_fe(), needs_hessians && mesh.has_affine_cells());
      return contributions;
    }

    static FormResult
    assemble_grouped_form(const std::shared_ptr<DofLayout> &layout,
                          const Mapping &mapping,
                          const unsigned int rank,
                          typename GroupedIntegrals::VolumeRules volume,
                          typename GroupedIntegrals::ExteriorRules exterior,
                          typename InteriorIntegrals::Rules interior)
    {
      if (rank > 2)
        throw std::invalid_argument("assembly supports only ranks 0, 1 and 2");
      const auto &dofs = layout->native();
      const auto &mesh = *layout->triangulation();
      const bool needs_hessians = GroupedIntegrals::needs_hessian_samples(volume);
      if (needs_hessians)
        mesh.validate_mapping(mapping);
      else
        validate_field_mapping(*layout, mapping);
      GroupedIntegrals evaluate(dofs, mapping, {rank}, std::move(volume), std::move(exterior),
                                needs_hessians && mesh.has_affine_cells());
      const bool has_interior = !interior.empty();
      InteriorIntegrals evaluate_interior(&dofs, mapping, dofs.get_fe(), {rank},
                                          std::move(interior));
      return assemble_raw(layout, rank, [&](const auto &cell) -> const CellTensor & {
        return evaluate.assemble(cell)[0];
      }, has_interior, has_interior ? &evaluate_interior : nullptr);
    }

    static double
    integrate_geometry(const Mesh &mesh,
                       const Mapping &mapping,
                       typename GroupedIntegrals::VolumeRules volume,
                       typename GroupedIntegrals::ExteriorRules exterior,
                       typename InteriorIntegrals::Rules interior)
    {
      mesh.validate_mapping_compatibility(mapping);
      const dealii::FE_Nothing<dim, spacedim> element(mesh.native_reference_cell());
      GroupedIntegrals evaluate(nullptr, mapping, element, {0},
                                std::move(volume), std::move(exterior));
      double integral = 0.;
      for (const auto &cell : mesh.native().active_cell_iterators())
        integral += evaluate.assemble(cell)[0].functional;
      if (!interior.empty())
        {
          InteriorIntegrals evaluate_interior(nullptr, mapping, element, {0}, std::move(interior));
          InteriorFaces<dim, dealii::Triangulation<dim>> faces(mesh.native());
          while (const auto face = faces.next())
            integral += evaluate_interior.assemble(*face)[0].functional;
        }
      return integral;
    }

    static auto
    assemble_grouped_system(const std::shared_ptr<DofLayout> &layout,
                            const std::shared_ptr<const Mapping> &mapping,
                            typename GroupedIntegrals::VolumeRules volume,
                            typename GroupedIntegrals::ExteriorRules exterior,
                            typename InteriorIntegrals::Rules interior,
                            const BoundaryValues &conditions,
                            const std::shared_ptr<SystemConstraints> &supplied,
                            const bool sampled_geometry)
    {
      const auto constraints =
        prepare_assembly_constraints(layout, mapping, conditions, supplied, sampled_geometry);
      GroupedIntegrals evaluate(layout->native(), *mapping, {2, 1},
                                std::move(volume), std::move(exterior));
      const bool has_interior = !interior.empty();
      const bool needs_flux = std::any_of(interior.begin(), interior.end(), [](const auto &rule) {
        return std::any_of(rule.second.begin(), rule.second.end(), [](const auto &group) {
          return std::get<0>(group) == 0;
        });
      });
      const auto &dofs = layout->native();
      InteriorIntegrals evaluate_interior(&dofs, *mapping, dofs.get_fe(), {2, 1},
                                          std::move(interior));
      return assemble_joint(layout, constraints, [&](const auto &cell) {
        const auto &tensors = evaluate.assemble(cell);
        return std::pair<const CellTensor &, const CellTensor &>(tensors[0], tensors[1]);
      }, needs_flux, has_interior ? &evaluate_interior : nullptr);
    }

    static void
    check_constraints(const DofLayout &layout, const SystemConstraints &constraints)
    {
      constraints.validate_for(layout);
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
    assemble_constrained(const std::shared_ptr<DofLayout> &layout,
                         const Mapping &mapping,
                         const CellRule &rule,
                         const KernelForm &form,
                         const SystemConstraints &constraints,
                         const unsigned int rank)
    {
      check_constraints(*layout, constraints);
      if (form.layout.rank != rank)
        throw std::invalid_argument("unexpected constrained form rank");
      const auto &dofs = layout->native();
      const auto &mesh = *layout->triangulation();
      mesh.validate_mapping(mapping);
      if (!form.component_aware && dofs.get_fe().n_components() != 1)
        throw std::invalid_argument("vector assembly requires component-aware kernels");
      assembly::detail::validate_components(form.layout, dofs.get_fe().n_components());
      const auto quadrature = resolve_cell_rule(mesh.native_reference_cell(), rule);
      const auto homogeneous = constraints.homogeneous();
      const auto &increments = homogeneous->constraints;
      Vector residual(rank == 1 ? dofs.n_dofs() : 0);
      std::shared_ptr<SparseOperator> matrix;
      if (rank == 2)
        matrix = std::make_shared<SparseOperator>(layout, increments);
      dealii::FEValues<dim, spacedim> values(mapping, dofs.get_fe(), quadrature,
                                CellKernel::cell_update_flags(form));
      CellKernel evaluate(form, dofs);
      std::vector<DofIndex> indices(dofs.get_fe().n_dofs_per_cell());
      for (const auto &cell : dofs.active_cell_iterators())
        {
          values.reinit(cell);
          const auto &tensor = evaluate.assemble(values);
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
          case linear::LinearTermination::accepted_iteration_limit:
            return "accepted_iteration_limit";
          case linear::LinearTermination::backend_unavailable:
            return "backend_unavailable";
          case linear::LinearTermination::factorization_failed:
            return "factorization_failed";
          case linear::LinearTermination::solve_failed:
            return "solve_failed";
          case linear::LinearTermination::non_finite_result:
            return "non_finite_result";
          case linear::LinearTermination::incompatible_matrix:
            return "incompatible_matrix";
          case linear::LinearTermination::iteration_limit:
            return "iteration_limit";
          case linear::LinearTermination::residual_tolerance_not_met:
            return "residual_tolerance_not_met";
        }
      throw std::logic_error("unknown linear termination status");
    }

    using NativeSolveResult = std::tuple<linear::LinearSolveReport,
                                         std::vector<double>, std::string>;

    static NativeSolveResult
    run_numeric_solve(const dealii::SparseMatrix<double> &matrix,
                      const std::vector<double> &rhs,
                      const Constraints &constraints,
                      const linear::SerialSolveOptions &options,
                      const std::optional<std::vector<double>> &initial_field = std::nullopt)
    {
      Vector solution;
      const auto native_rhs = to_native(rhs, matrix.m());
      const auto native_initial = initial_field ?
        std::optional<Vector>(to_native(*initial_field, matrix.m())) : std::nullopt;
      try
        {
          const auto report = linear::solve_serial(matrix, native_rhs, constraints,
                                                   options, solution,
                                                   native_initial ? &*native_initial : nullptr);
          return {report, to_list(solution), ""};
        }
      catch (const linear::LinearSolveError &error)
        {
          return {error.report, {}, error.what()};
        }
    }

    static NativeSolveResult
    run_serial(const SparseOperator &matrix,
               const std::vector<double> &rhs,
               const SystemConstraints &constraints,
               const linear::SerialSolveOptions &options,
               const std::optional<std::vector<double>> &initial_field = std::nullopt)
    {
      constraints.validate();
      matrix.validate_layout(*constraints.layout);
      if (constraints.size != matrix.entries.m())
        throw std::invalid_argument("the constraints and matrix sizes differ");
      return run_numeric_solve(matrix.entries, rhs, constraints.constraints, options, initial_field);
    }

    static auto
    solve_assembled(const SparseOperator &matrix,
                    const std::vector<double> &rhs,
                    const SystemConstraints &constraints,
                    const std::string &backend)
    {
      auto [report, values, message] = run_serial(matrix, rhs, constraints, {backend});
      return std::make_tuple(termination_name(report.termination), std::move(values),
                             report.residual_norm, std::move(message));
    }

    static std::shared_ptr<linear::BlockSSORSetup>
    make_block_ssor(const std::shared_ptr<SparseOperator> &matrix,
                    const std::optional<DofIndex> block_size,
                    const std::optional<double> relaxation,
                    const std::optional<linear::BlockSSORData> &data)
    {
      matrix->validate();
      if (data && (block_size || relaxation))
        throw std::invalid_argument("Specify BlockSSOR AdditionalData or block_size and relaxation");
      auto width = block_size;
      if (!data && !width)
        {
          const auto *layout = matrix->associated_layout();
          if (layout == nullptr)
            throw std::invalid_argument("BlockSSOR requires explicit block_size for an unassociated matrix");
          width = linear::infer_block_ssor_cell_size(layout->native());
        }
      const auto settings = data ? *data : linear::BlockSSORData(*width, relaxation.value_or(1.));
      return std::make_shared<linear::BlockSSORSetup>(
        std::shared_ptr<const linear::BlockSSORMatrix>(matrix, &matrix->entries),
        [matrix] { matrix->validate(); }, settings);
    }

    static void
    configure_block_ssor(linear::SerialSolveOptions &options,
                         const std::shared_ptr<SparseOperator> &matrix,
                         const std::optional<DofIndex> block_size,
                         const std::optional<linear::BlockSSORData> &data,
                         const std::shared_ptr<linear::BlockSSORSetup> &setup)
    {
      if (!options.gmres || options.gmres->preconditioner != "block_ssor")
        {
          if (block_size || data || setup)
            throw std::invalid_argument("BlockSSOR options require GMRES with preconditioner='block_ssor'");
          return;
        }
      auto &settings = *options.gmres;
      if (setup && (block_size || data || settings.omega))
        throw std::invalid_argument("An initialized BlockSSOR owns its settings");
      settings.block_ssor = setup ? setup : make_block_ssor(matrix, block_size, settings.omega, data);
      settings.omega.reset();
    }

    static linear::SerialSolveOptions
    serial_options(const std::string &backend,
                   const std::optional<std::string> &preconditioner,
                   const std::optional<double> omega,
                   const std::optional<double> rtol,
                   const std::optional<double> atol,
                   const unsigned int max_iterations,
                   const std::optional<linear::SolverData> &additional_data,
                   const std::optional<unsigned int> max_basis_size,
                   const linear::IterationPolicy &policy)
    {
      linear::SerialSolveOptions options{backend};
      options.iteration_policy = policy;
      options.additional_data = additional_data;
      options.max_basis_size = max_basis_size;
      if (backend == "cg")
        options.cg = linear::CGOptions{
          preconditioner ? std::string_view(*preconditioner) : "ssor",
          omega, rtol.value_or(1e-6), atol.value_or(0.0), max_iterations};
      if (backend == "gmres" && (preconditioner || omega || rtol || atol || max_iterations != 1000 ||
                                 policy.reduction || policy.accept_max_iterations || policy.record_history.has_value()))
        options.gmres = linear::GMRESOptions{
          preconditioner ? std::string_view(*preconditioner) : "identity",
          omega, rtol.value_or(1e-12), atol.value_or(1e-14), max_iterations};
      return options;
    }

    static auto
    solve_result(NativeSolveResult result)
    {
      auto [report, values, message] = std::move(result);
      nb::dict diagnostics;
      diagnostics["iterations"] = report.iterations;
      diagnostics["algebraic_residual_norm"] = nb::cast(report.residual_norm);
      diagnostics["monitored_residual_norm"] = nb::cast(report.monitored_residual_norm);
      diagnostics["free_residual_norm"] = nb::cast(report.free_residual_norm);
      diagnostics["residual_tolerance"] = nb::cast(report.residual_tolerance);
      diagnostics["initial_algebraic_residual_norm"] = nb::cast(report.initial_algebraic_residual_norm);
      diagnostics["_additional_data"] = nb::cast(std::move(report.additional_data));
      diagnostics["_preconditioner_additional_data"] =
        nb::cast(std::move(report.preconditioner_additional_data));
      diagnostics["_residual_history"] = nb::cast(std::move(report.residual_history));
      return std::make_tuple(termination_name(report.termination), std::move(values),
                             std::move(diagnostics), std::move(message));
    }

    static auto
    solve_assembled_report(const std::shared_ptr<SparseOperator> &matrix,
                           const std::vector<double> &rhs,
                           const SystemConstraints &constraints,
                           const std::string &backend,
                           const std::optional<std::string> &preconditioner,
                           const std::optional<double> omega,
                           const std::optional<double> rtol,
                           const std::optional<double> atol,
                           const unsigned int max_iterations,
                           const std::optional<std::vector<double>> &initial_field,
                           const std::optional<DofIndex> block_size,
                           const std::optional<linear::BlockSSORData> &preconditioner_data,
                           const std::shared_ptr<linear::BlockSSORSetup> &block_ssor_setup,
                           const std::optional<linear::SolverData> &additional_data,
                           const std::optional<unsigned int> max_basis_size,
                           const std::optional<double> reduction,
                           const bool accept_max_iterations,
                           const std::optional<bool> record_residual_history)
    {
      auto options = serial_options(backend, preconditioner, omega, rtol, atol,
                                    max_iterations, additional_data, max_basis_size,
                                    {reduction, accept_max_iterations, record_residual_history});
      configure_block_ssor(options, matrix, block_size, preconditioner_data, block_ssor_setup);
      return solve_result(run_serial(*matrix, rhs, constraints, options, initial_field));
    }

    static auto
    solve_sparse_report(const std::shared_ptr<SparseOperator> &matrix,
                        const std::vector<double> &rhs,
                        const DofLayout &layout,
                        const std::string &backend,
                        const std::optional<std::string> &preconditioner,
                        const std::optional<double> omega,
                        const std::optional<double> rtol,
                        const std::optional<double> atol,
                        const unsigned int max_iterations,
                        const std::optional<DofIndex> block_size,
                        const std::optional<linear::BlockSSORData> &preconditioner_data,
                        const std::shared_ptr<linear::BlockSSORSetup> &block_ssor_setup,
                        const std::optional<linear::SolverData> &additional_data,
                        const std::optional<unsigned int> max_basis_size,
                           const std::optional<double> reduction,
                           const bool accept_max_iterations,
                           const std::optional<bool> record_residual_history)
    {
      if (matrix->associated_layout() || preconditioner != "block_ssor")
        matrix->validate_layout(layout);
      const auto size = layout.native().n_dofs();
      const auto &entries = matrix->entries;
      if (size == 0 || entries.m() != size || entries.n() != size ||
          rhs.size() != size || !entries.get_sparsity_pattern().is_compressed())
        throw std::invalid_argument("a compressed square matrix and RHS must match the DoF count");
      for (const auto &entry : entries)
        if (!std::isfinite(entry.value()))
          throw std::invalid_argument("matrix entries must be finite");
      if (!std::all_of(rhs.begin(), rhs.end(), [](const double value) {
            return std::isfinite(value);
          }))
        throw std::invalid_argument("right-hand side entries must be finite");

      Constraints empty;
      empty.close();
      auto options = serial_options(backend, preconditioner, omega, rtol, atol,
                                    max_iterations, additional_data, max_basis_size,
                                    {reduction, accept_max_iterations, record_residual_history});
      configure_block_ssor(options, matrix, block_size, preconditioner_data, block_ssor_setup);
      return solve_result(run_numeric_solve(entries, rhs, empty, options));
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
                      InputList, std::vector<double>, std::vector<std::vector<double>>,
                      std::vector<typename KernelForm::CoefficientLayout>>(),
             "path"_a, "rank"_a, "test_slots"_a, "trial_slots"_a, "inputs"_a,
             "constants"_a = std::vector<double>{},
             "coefficients"_a = std::vector<std::vector<double>>{},
             "coefficient_layouts"_a = std::vector<typename KernelForm::CoefficientLayout>{})
        .def_static("from_interior", &KernelForm::from_interior,
                    "path"_a, "rank"_a, "test_slots"_a, "trial_slots"_a,
                    "inputs"_a, "constants"_a, "coefficients"_a,
                    "coefficient_layouts"_a)
        .def_static("from_components", &KernelForm::from_components,
                    "path"_a, "rank"_a, "test_slots"_a, "trial_slots"_a, "inputs"_a,
                    "constants"_a = std::vector<double>{},
                    "coefficients"_a = std::vector<std::vector<double>>{},
                    "coefficient_layouts"_a = std::vector<typename KernelForm::CoefficientLayout>{});
      module.def("_require_algebra_backend", &require_algebra_backend, "backend"_a.noconvert());
      auto matrix_type = nb::class_<SparseOperator>(module, "SparseMatrix");
      if constexpr (dim == 2 && spacedim == 2)
        matrix_type.def(nb::new_([](const CompressedPattern &pattern, const std::string &backend) {
          require_algebra_backend(backend);
          auto snapshot = pattern.snapshot();
          return std::make_unique<SparseOperator>(std::move(snapshot.entries),
                                                  std::move(snapshot.layout),
                                                  snapshot.generation,
                                                  snapshot.mg_level,
                                                  snapshot.mg_generation);
        }), "pattern"_a, nb::kw_only(), "backend"_a.noconvert() = algebra_backend);
      bind_sparse_matrix_operations(matrix_type);
      register_matrix_tools<DofLayout>(module);
      matrix_type
        .def_prop_ro("backend", [](const SparseOperator &) { return algebra_backend; })
        .def_prop_ro("dim", [](const SparseOperator &) { return dim; })
        .def_prop_ro("spacedim", [](const SparseOperator &) { return spacedim; })
        .def("_validate_layout", &SparseOperator::validate_layout, "layout"_a)
        .def_prop_ro("shape", [](const SparseOperator &matrix) {
          matrix.validate();
          return std::make_tuple(matrix.entries.m(), matrix.entries.n());
        })
        .def("el", [](const SparseOperator &matrix, DofIndex i, DofIndex j) {
          matrix.validate();
          check_index(i, matrix.entries.m());
          check_index(j, matrix.entries.n());
          return matrix.entries.el(i, j);
        })
        .def("vmult", [](const SparseOperator &matrix, const std::vector<double> &src) {
          matrix.validate();
          const auto values = to_native(src, matrix.entries.n());
          Vector result(matrix.entries.m());
          matrix.entries.vmult(result, values);
          return to_list(result);
        });
      register_affine_constraints(module, &apply_constraints);
      module.def("_prepare_block_ssor", &make_block_ssor, "matrix"_a,
                 "block_size"_a.none() = nb::none(), "relaxation"_a.none() = nb::none(),
                 "additional_data"_a.none() = nb::none());
      register_boundary_values<dim, spacedim>(module);
      register_vector_boundary_trace<dim, spacedim>(module);
      module.def("prepare_constraints", &SystemConstraints::prepare,
                 "layout"_a, "mapping"_a, "bcs"_a, "sampled_geometry"_a = false);
      if constexpr (dim == 2 && spacedim == 2)
        module.def("apply_matrix_free", &apply_matrix_free, "layout"_a, "mapping"_a,
                   "quadrature_points_per_axis"_a, "form"_a, "constraints"_a,
                   "direction_index"_a, "direction"_a);
      module.def("apply_constraints", &apply_constraints, "constraints"_a, "values"_a);
      module.def("update_constraints", &update_constraints, "constraints"_a,
                 "state"_a, "increment"_a, "step"_a = 1.0);
      if constexpr (dim == 2 && spacedim == 2)
        {
          module.def("assemble_residual", [](const std::shared_ptr<DofLayout> &layout,
                     const Mapping &mapping,
                     const CellRule &rule, const KernelForm &form,
                     const SystemConstraints &constraints) {
            return assemble_constrained(layout, mapping, rule, form, constraints, 1);
          }, "layout"_a, "mapping"_a, "quadrature_points_per_axis"_a, "form"_a, "constraints"_a);
          module.def("assemble_tangent", [](const std::shared_ptr<DofLayout> &layout,
                     const Mapping &mapping,
                     const CellRule &rule, const KernelForm &form,
                     const SystemConstraints &constraints) {
            return assemble_constrained(layout, mapping, rule, form, constraints, 2);
          }, "layout"_a, "mapping"_a, "quadrature_points_per_axis"_a, "form"_a, "constraints"_a);
        }
      if constexpr (dim == 2 && spacedim == 2)
        module.def("_assemble_cell_functionals", &assemble_cell_functionals, "mesh"_a,
                   "layout"_a.none(), "mapping"_a, "volume"_a, "interior"_a);
      module.def("assemble_form", &assemble_form, "layout"_a, "mapping"_a,
                 "quadrature_points_per_axis"_a, "form"_a);
      module.def("_snapshot_assembly_constraints", &snapshot_assembly_constraints,
                 "layout"_a, "mapping"_a, "constraints"_a);
      module.def("assemble_system", &assemble_system, "layout"_a, "mapping"_a,
                 "quadrature_points_per_axis"_a, "bilinear"_a, "linear"_a, "bcs"_a,
                 "constraints"_a.none() = nb::none(), "sampled_geometry"_a = false);
      module.def("solve_serial", &solve_assembled, "matrix"_a, "rhs"_a,
                 "constraints"_a, "backend"_a);
      module.def("_solve_serial_report", &solve_assembled_report, "matrix"_a, "rhs"_a,
                 "constraints"_a, "backend"_a, "preconditioner"_a.none() = nb::none(),
                 "omega"_a.none() = nb::none(), "rtol"_a.none() = nb::none(),
                 "atol"_a.none() = nb::none(), "max_iterations"_a = 1000,
                 "initial_field"_a.none() = nb::none(),
                 "block_size"_a.none() = nb::none(), "preconditioner_additional_data"_a.none() = nb::none(),
                 "block_ssor_setup"_a.none() = nb::none(),
                 "additional_data"_a.none() = nb::none(), "max_basis_size"_a.none() = nb::none(),
                 "reduction"_a.none() = nb::none(), "accept_max_iterations"_a = false,
                 "record_residual_history"_a.none() = nb::none());
      module.def("_solve_sparse_report", &solve_sparse_report, "matrix"_a, "rhs"_a,
                 "layout"_a, "backend"_a, "preconditioner"_a.none() = nb::none(),
                 "omega"_a.none() = nb::none(), "rtol"_a.none() = nb::none(),
                 "atol"_a.none() = nb::none(), "max_iterations"_a = 1000,
                 "block_size"_a.none() = nb::none(), "preconditioner_additional_data"_a.none() = nb::none(),
                 "block_ssor_setup"_a.none() = nb::none(),
                 "additional_data"_a.none() = nb::none(), "max_basis_size"_a.none() = nb::none(),
                 "reduction"_a.none() = nb::none(), "accept_max_iterations"_a = false,
                 "record_residual_history"_a.none() = nb::none());
      module.def("_jacobi_diagonal", [](const SparseOperator &matrix, double omega) {
        matrix.validate();
        return linear::jacobi_diagonal(matrix.entries, omega);
      }, "matrix"_a, "omega"_a);
      if constexpr (dim == 2 && spacedim == 2)
        {
          module.def("_integrate_geometry", &integrate_geometry, "mesh"_a, "mapping"_a,
                     "volume"_a, "exterior"_a, "interior"_a);
          module.def("_assemble_grouped_form", &assemble_grouped_form, "layout"_a,
                     "mapping"_a, "rank"_a, "volume"_a, "exterior"_a, "interior"_a);
          module.def("_assemble_grouped_system", &assemble_grouped_system, "layout"_a,
                     "mapping"_a, "volume"_a, "exterior"_a, "interior"_a, "bcs"_a,
                     "constraints"_a.none() = nb::none(), "sampled_geometry"_a = false);
          using LocalCellAssembly = LocalCellEvaluator<KernelForm>;
          nb::class_<LocalCellAssembly>(module, "_LocalCellAssembly")
            .def(nb::init<std::shared_ptr<DofLayout>, std::shared_ptr<const Mapping>,
                          std::vector<unsigned int>, typename LocalCellAssembly::VolumeRules,
                          typename LocalCellAssembly::ExteriorRules, bool,
                          typename LocalCellAssembly::InteriorRules>())
            .def("cell", &LocalCellAssembly::cell, "cell"_a)
            .def("face", &LocalCellAssembly::face, "cell"_a, "face_no"_a)
            .def("interior_face", &LocalCellAssembly::interior_face,
                 "plus"_a, "plus_face"_a, "plus_subface"_a.none(),
                 "minus"_a, "minus_face"_a, "minus_subface"_a.none())
            // Keep the calling thread's GIL while workers read native mesh/input state.
            .def("assemble_workstream", &LocalCellAssembly::assemble_workstream,
                 "constraints"_a);
        }
    }
  };
} // namespace py_dealii::detail

#endif
