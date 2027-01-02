#ifndef PY_DEALII_INTERIOR_FACET_INTEGRALS_H
#define PY_DEALII_INTERIOR_FACET_INTEGRALS_H

#include "assembly/cell_assembly.h"
#include "discretization/interior_faces.h"
#include "discretization/quadrature_rule.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <tuple>
#include <type_traits>

namespace py_dealii::assembly
{
  // Both basis traces use one joint local numbering. A continuous global DoF
  // can have a local shape on both sides, while a DG DoF has only one.
  template <int dim, typename KernelForm>
  class GroupedInteriorIntegrals
  {
    using Dofs = dealii::DoFHandler<dim>;
    using Mapping = dealii::Mapping<dim>;
    using Element = dealii::FiniteElement<dim>;
    using Values = dealii::FEInterfaceValues<dim>;
    using Index = dealii::types::global_dof_index;
    using Source = typename KernelForm::Source;

  public:
    using Group = std::tuple<std::size_t, std::optional<dealii::types::boundary_id>,
                             std::shared_ptr<const KernelForm>>;
    using Rules = std::vector<std::pair<QuadratureRule, std::vector<Group>>>;

    GroupedInteriorIntegrals(const Dofs *dofs, const Mapping &mapping,
                             const Element &element, std::vector<unsigned int> ranks,
                             Rules rules)
      : dofs(dofs), mapping(mapping), element(element), ranks(std::move(ranks)),
        totals(this->ranks.size())
    {
      for (auto &[rule, groups] : rules)
        {
          Batch batch{std::move(rule)};
          for (auto &[target, marker, kernel] : groups)
            {
              if (marker || !kernel || !kernel->interior || target >= this->ranks.size() ||
                  kernel->layout.rank != this->ranks[target])
                throw std::invalid_argument("invalid interior facet integral group");
              if (!dofs && (kernel->layout.rank != 0 || !kernel->coefficients.empty()))
                throw std::invalid_argument("interior facet forms with fields require a DoF layout");
              detail::validate_components(kernel->layout, element.n_components());
              batch.flags |= basis_update_flags(kernel->layout) | kernel->flags;
              auto fields = capture_coefficients(*kernel);
              batch.entries.push_back({target, std::move(kernel), std::move(fields)});
            }
          batches.push_back(std::move(batch));
        }
    }

    const std::vector<Index> &indices() const { return joint_indices; }

    template <class Mesh>
    const std::vector<CellTensor> &
    assemble(const InteriorFace<dim, Mesh> &face)
    {
      const auto entity = face.plus.cell->reference_cell().face_reference_cell(face.plus.face);
      if (entity != face.minus.cell->reference_cell().face_reference_cell(face.minus.face))
        throw std::invalid_argument("interior facet sides require the same reference face");
      joint_indices.clear();
      for (std::size_t i = 0; i < ranks.size(); ++i)
        totals[i].functional = 0.;
      bool first = true;
      for (auto &batch : batches)
        {
          if (!batch.values || entity != batch.entity)
            {
              batch.quadrature = resolve_quadrature(entity, batch.rule);
              batch.values = std::make_unique<Values>(mapping, element, *batch.quadrature,
                                                       batch.flags);
              batch.entity = entity;
            }
          auto &values = *batch.values;
          reinit_interface(values, face);
          const auto permutation = align_interface_points(values, face);
          validate_geometry(values, permutation, batch.flags);
          if (first)
            {
              if (dofs)
                joint_indices = values.get_interface_dof_indices();
              const auto size = joint_indices.size();
              for (std::size_t i = 0; i < ranks.size(); ++i)
                if (ranks[i] == 1)
                  totals[i].vector.reinit(size);
                else if (ranks[i] == 2)
                  totals[i].matrix.reinit(size, size);
              first = false;
            }
          for (auto &entry : batch.entries)
            accumulate(values, permutation, face, *batch.quadrature, entry, totals[entry.target]);
        }
      return totals;
    }

  private:
    struct Samples
    {
      dealii::UpdateFlags flags = dealii::update_default;
      std::vector<double> values;
      std::vector<dealii::Tensor<1, dim>> gradients;
    };

    struct Field
    {
      const Dofs *owner = nullptr;
      dealii::Vector<double> coefficients;
      std::array<dealii::UpdateFlags, 2> flags{};
      std::array<std::vector<Samples>, 2> samples;
      std::optional<dealii::Quadrature<dim - 1>> rule;
      std::unique_ptr<Values> auxiliary;
    };

    struct Entry
    {
      std::size_t target;
      std::shared_ptr<const KernelForm> kernel;
      std::vector<Field> fields;
    };

    struct Batch
    {
      QuadratureRule rule;
      std::vector<Entry> entries;
      std::optional<dealii::Quadrature<dim - 1>> quadrature;
      std::unique_ptr<Values> values;
      dealii::UpdateFlags flags = dealii::update_quadrature_points | dealii::update_JxW_values;
      dealii::ReferenceCell<dim - 1> entity = dealii::ReferenceCells::Invalid<dim - 1>;
    };

    static void
    validate_geometry(const Values &values, const std::vector<unsigned int> &permutation,
                      const dealii::UpdateFlags flags)
    {
      const auto &plus = values.get_fe_face_values(0);
      const auto &minus = values.get_fe_face_values(1);
      constexpr double tolerance = 1e-10;
      for (const auto q : plus.quadrature_point_indices())
        {
          const double a = plus.JxW(q), b = minus.JxW(permutation[q]);
          if (!std::isfinite(a) || !std::isfinite(b) ||
              std::abs(a - b) > tolerance * std::max(std::abs(a), std::abs(b)))
            throw std::invalid_argument("the interface sides have inconsistent quadrature weights");
          if ((flags & dealii::update_normal_vectors) &&
              !((plus.normal_vector(q) + minus.normal_vector(permutation[q])).norm() <= tolerance))
            throw std::invalid_argument("the interface sides have inconsistent normal orientations");
        }
    }

    std::vector<Field>
    capture_coefficients(const KernelForm &kernel) const
    {
      std::vector<Field> fields(kernel.coefficients.size());
      for (std::size_t i = 0; i < fields.size(); ++i)
        {
          auto &field = fields[i];
          field.owner = dofs;
          if (!kernel.coefficient_layouts.empty())
            {
              const auto &[layout, generation] = kernel.coefficient_layouts[i];
              if (!layout)
                throw std::invalid_argument("a coefficient DoF layout is required");
              field.owner = &layout->native();
              if (layout->layout_generation() != generation)
                throw std::invalid_argument("the coefficient refers to a stale DoF layout");
            }
          const auto &owner = *field.owner;
          if (&owner.get_triangulation() != &dofs->get_triangulation() ||
              kernel.coefficients[i].size() != owner.n_dofs())
            throw std::invalid_argument("invalid coefficient layout for an interior facet");
          for (auto &side : field.samples)
            side.resize(owner.get_fe().n_components());
          field.coefficients.reinit(owner.n_dofs());
          std::copy(kernel.coefficients[i].begin(), kernel.coefficients[i].end(),
                    field.coefficients.begin());
        }
      for (std::size_t k = 0; k < kernel.inputs.size(); ++k)
        {
          const auto &input = kernel.inputs[k];
          if (input.source != Source::value && input.source != Source::gradient)
            continue;
          auto &field = fields[input.index];
          const auto side = kernel.input_sides[k];
          if (input.component >= field.samples[side].size())
            throw std::invalid_argument("coefficient component exceeds interior facet field shape");
          const auto flag = input.source == Source::value ? dealii::update_values : dealii::update_gradients;
          field.flags[side] |= flag;
          field.samples[side][input.component].flags |= flag;
        }
      return fields;
    }

    template <class Mesh>
    void
    sample_coefficients(const Values &values, const InteriorFace<dim, Mesh> &face,
                        const dealii::Quadrature<dim - 1> &rule, Entry &entry) const
    {
      if constexpr (std::is_same_v<Mesh, Dofs>)
        for (auto &field : entry.fields)
          {
            if ((field.flags[0] | field.flags[1]) == dealii::update_default)
              continue;
            if (field.owner != dofs)
              {
                if (!field.auxiliary || !(*field.rule == rule))
                  {
                    field.auxiliary = std::make_unique<Values>(mapping, field.owner->get_fe(), rule,
                                                               field.flags[0] | field.flags[1]);
                    field.rule = rule;
                  }
                const InteriorFace<dim> source{
                  {face.plus.cell->as_dof_handler_iterator(*field.owner), face.plus.face,
                   face.plus.subface},
                  {face.minus.cell->as_dof_handler_iterator(*field.owner), face.minus.face,
                   face.minus.subface}};
                reinit_interface(*field.auxiliary, source);
              }
            for (unsigned int side = 0; side < 2; ++side)
              {
                const auto &trace = (field.auxiliary ? *field.auxiliary : values).get_fe_face_values(side);
                auto &samples = field.samples[side];
                for (unsigned int component = 0; component < samples.size(); ++component)
                  {
                    auto &result = samples[component];
                    if (result.flags & dealii::update_values)
                      {
                        result.values.resize(trace.n_quadrature_points);
                        if (samples.size() == 1)
                          trace.get_function_values(field.coefficients, result.values);
                        else
                          trace[dealii::FEValuesExtractors::Scalar(component)].get_function_values(
                            field.coefficients, result.values);
                      }
                    if (result.flags & dealii::update_gradients)
                      {
                        result.gradients.resize(trace.n_quadrature_points);
                        if (samples.size() == 1)
                          trace.get_function_gradients(field.coefficients, result.gradients);
                        else
                          trace[dealii::FEValuesExtractors::Scalar(component)].get_function_gradients(
                            field.coefficients, result.gradients);
                      }
                  }
              }
          }
    }

    template <class Mesh>
    void
    accumulate(const Values &values, const std::vector<unsigned int> &permutation,
               const InteriorFace<dim, Mesh> &face, const dealii::Quadrature<dim - 1> &rule,
               Entry &entry, CellTensor &total) const
    {
      sample_coefficients(values, face, rule, entry);
      const auto &kernel = *entry.kernel;
      const auto &plus = values.get_fe_face_values(0);
      const auto &form = kernel.layout;
      const auto n_test = form.test_slots.size(), n_trial = form.trial_slots.size();
      const auto n_dofs = joint_indices.size();
      std::vector<double> inputs(kernel.inputs.size());
      std::vector<double> outputs(form.rank == 0 ? 1 :
                                  n_test * (form.rank == 2 ? n_trial : 1));
      std::vector<double> tests(n_dofs * n_test), trials(n_dofs * n_trial);
      for (const auto q : plus.quadrature_point_indices())
        {
          const std::array<unsigned int, 2> point{q, permutation[q]};
          for (std::size_t k = 0; k < kernel.inputs.size(); ++k)
            {
              const auto &[source, index, component, axis, second_axis] = kernel.inputs[k];
              const auto side = kernel.input_sides[k];
              switch (source)
                {
                  case Source::constant: inputs[k] = kernel.constants[index]; break;
                  case Source::coordinate: inputs[k] = plus.quadrature_point(q)[index]; break;
                  case Source::normal:
                    inputs[k] = (side == 0 ? 1. : -1.) * plus.normal_vector(q)[index];
                    break;
                  case Source::value:
                    inputs[k] = entry.fields[index].samples[side][component].values[point[side]];
                    break;
                  case Source::gradient:
                    inputs[k] = entry.fields[index].samples[side][component].gradients[point[side]][axis];
                    break;
                  default: throw std::invalid_argument("unsupported interior facet input");
                }
            }
          const auto status = kernel.point(inputs.data(), outputs.data());
          if (status != 0)
            throw PointwiseEvaluationError("Interior facet pointwise kernel failed at quadrature point " +
                                           std::to_string(q) + " with status " + std::to_string(status));

          const double weight = plus.JxW(q);
          if (form.rank == 0)
            {
              total.functional += weight * outputs[0];
              continue;
            }

          const auto sample = [&](const auto &slots, const auto &sides,
                                  const auto &local, double *out) {
            for (std::size_t r = 0; r < slots.size(); ++r)
              {
                const auto side = sides[r];
                out[r] = local[side] == dealii::numbers::invalid_unsigned_int ? 0. :
                  detail::sample(values.get_fe_face_values(side), local[side], point[side], slots[r]);
              }
          };
          for (std::size_t i = 0; i < n_dofs; ++i)
            {
              const auto local = values.interface_dof_to_dof_indices(i);
              sample(form.test_slots, kernel.test_sides, local, tests.data() + i * n_test);
              if (form.rank == 2)
                sample(form.trial_slots, kernel.trial_sides, local, trials.data() + i * n_trial);
            }

          for (std::size_t i = 0; i < n_dofs; ++i)
            for (std::size_t r = 0; r < n_test; ++r)
              {
                const double test = weight * tests[i * n_test + r];
                if (form.rank == 1)
                  total.vector(i) += test * outputs[r];
                else
                  for (std::size_t j = 0; j < n_dofs; ++j)
                    for (std::size_t c = 0; c < n_trial; ++c)
                      total.matrix(i, j) += test * outputs[r * n_trial + c] * trials[j * n_trial + c];
              }
        }
    }

    const Dofs *dofs;
    const Mapping &mapping;
    const Element &element;
    std::vector<unsigned int> ranks;
    std::vector<Batch> batches;
    std::vector<CellTensor> totals;
    std::vector<Index> joint_indices;
  };
} // namespace py_dealii::assembly

#endif
