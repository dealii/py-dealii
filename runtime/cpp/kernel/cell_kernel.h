#ifndef PY_DEALII_CELL_KERNEL_H
#define PY_DEALII_CELL_KERNEL_H

#include "discretization/native_types.h"
#include "discretization/quadrature_rule.h"

#include "assembly/cell_assembly.h"

#include <deal.II/base/quadrature.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/reference_cell.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace py_dealii::assembly
{
  template <int dim, int spacedim, typename KernelForm>
  class KernelEvaluation
  {
    using Dofs = dealii::DoFHandler<dim, spacedim>;
    using Layout = DofLayoutHandle<dim, spacedim>;
    using Element = dealii::FiniteElement<dim, spacedim>;
    using ValuesBase = dealii::FEValuesBase<dim, spacedim>;

  public:
    KernelEvaluation(const KernelForm &form,
                     const dealii::DoFHandler<dim, spacedim> &dofs,
                     const bool affine_cell = false)
      : KernelEvaluation(form, &dofs, affine_cell)
    {}

    KernelEvaluation(const KernelForm &form,
                     const dealii::DoFHandler<dim, spacedim> *dofs,
                     const bool affine_cell = false)
      : form(form)
      , input(form.inputs.size())
      , fields(form.coefficients.size())
      , sample_rows(form.quadrature_coefficients.size())
    {
      if (!dofs && (form.layout.rank != 0 || !fields.empty()))
        throw std::invalid_argument("geometry-only assembly requires a rank-zero form without fields");
      if (form.flags & dealii::update_hessians)
        if (!dofs || !affine_cell || dim != 2 || spacedim != 2)
          throw std::invalid_argument(
            "Physical coefficient Hessians require scalar FE_Q on planar affine quadrilateral cells");

      for (std::size_t i = 0; i < fields.size(); ++i)
        {
          auto &field = fields[i];
          const Dofs *owner = dofs;
          if (!form.coefficient_layouts.empty())
            {
              const auto &[layout, generation] = form.coefficient_layouts[i];
              if (!layout)
                throw std::invalid_argument("a coefficient DoF layout is required");
              owner = &current_layout(*layout, generation);
              if (owner != dofs)
                {
                  if (&owner->get_triangulation() != &dofs->get_triangulation())
                    throw std::invalid_argument("coefficient DoF layouts must share the exact triangulation");
                  if (!compatible_elements(owner->get_fe(), dofs->get_fe()))
                    throw std::invalid_argument("independent coefficient layouts require scalar FE_Q or FE_DGQ");
                  field.layout = layout.get();
                  field.generation = generation;
                  field.foreign_element = layout->finite_element();
                }
            }
          field.element = field.foreign_element ? field.foreign_element.get() : &owner->get_fe();
          const auto &coefficient = form.coefficients[i];
          if (coefficient.size() != owner->n_dofs())
            throw std::invalid_argument("the vector length does not match the coefficient DoF layout");
          field.values.reinit(owner->n_dofs());
          std::copy(coefficient.begin(), coefficient.end(), field.values.begin());
          field.component.resize(field.element->n_components());
        }

      for (std::size_t i = 0; i < form.inputs.size(); ++i)
        {
          const auto &[source, index, component, axis, second_axis] = form.inputs[i];
          if (source == Source::constant)
            input[i] = form.constants[index];
          else if (source == Source::quadrature_sample &&
                   index >= form.quadrature_coefficients.size())
            throw std::invalid_argument("quadrature coefficient samples are required");
          else if (source == Source::value || source == Source::gradient ||
                   source == Source::hessian)
            {
              auto &field = fields[index];
              if (component >= field.component.size())
                throw std::invalid_argument("coefficient component exceeds element value shape");
              auto &samples = field.component[component];
              if (source == Source::value)
                {
                  samples.values.emplace();
                  field.flags |= dealii::update_values;
                }
              else if (source == Source::gradient)
                {
                  samples.gradients.emplace();
                  field.flags |= dealii::update_gradients;
                }
              else
                {
                  if (!dynamic_cast<const dealii::FE_Q<dim, spacedim> *>(field.element))
                    throw std::invalid_argument("Physical coefficient Hessians require scalar FE_Q on planar affine quadrilateral cells");
                  samples.hessians.emplace();
                  field.flags |= dealii::update_hessians;
                }
            }
        }
    }

    static dealii::UpdateFlags
    update_flags(const KernelForm &form)
    {
      return assembly::basis_update_flags(form.layout) | form.flags;
    }

    static dealii::UpdateFlags
    cell_update_flags(const KernelForm &form)
    {
      if (form.flags & dealii::update_normal_vectors)
        throw std::invalid_argument("Facet normals require an exterior face");
      return update_flags(form);
    }

    template <typename Values>
    const assembly::CellTensor &
    assemble(const Values &values,
             const std::optional<unsigned int> face = std::nullopt)
    {
      prepare(values, face);
      try
        {
          assembly::assemble_cell(values, form.layout,
            [this, &values](const unsigned int q, double *out) {
              return evaluate_point(values, q, out);
            }, tensor);
        }
      catch (const assembly::PointwiseEvaluationError &error)
        {
          throw assembly::PointwiseEvaluationError(
            "Cell " + values.get_cell()->id().to_string() +
            (face ? ", face " + std::to_string(*face) : "") + ": " + error.what());
        }
      return tensor;
    }

  private:
    struct Samples
    {
      std::optional<std::vector<double>> values;
      std::optional<std::vector<dealii::Tensor<1, spacedim>>> gradients;
      std::optional<std::vector<dealii::Tensor<2, spacedim>>> hessians;
    };

    struct Field
    {
      dealii::Vector<double> values;
      std::vector<Samples> component;
      const Element *element = nullptr;
      const Layout *layout = nullptr;
      std::shared_ptr<const Element> foreign_element;
      std::uint64_t generation = 0;
      dealii::UpdateFlags flags = dealii::update_default;
      std::unique_ptr<ValuesBase> evaluator;
    };

    static const Dofs &
    current_layout(const Layout &owner, const std::uint64_t generation)
    {
      const auto &dofs = owner.native();
      if (owner.layout_generation() != generation)
        throw std::invalid_argument("the coefficient refers to a stale DoF layout");
      return dofs;
    }

    static bool
    compatible_elements(const Element &left, const Element &right)
    {
      const auto scalar_q = [](const Element &element) {
        return dynamic_cast<const dealii::FE_Q<dim, spacedim> *>(&element) ||
               dynamic_cast<const dealii::FE_DGQ<dim, spacedim> *>(&element);
      };
      return scalar_q(left) && scalar_q(right);
    }

    template <typename Values>
    const ValuesBase &
    coefficient_values(Field &field, const Values &reference,
                       const std::optional<unsigned int> face)
    {
      if (!field.layout)
        return reference;
      const auto &owner = current_layout(*field.layout, field.generation);
      const auto &mapping = reference.get_mapping();
      const auto &quadrature = reference.get_quadrature();
      auto *values = dynamic_cast<Values *>(field.evaluator.get());
      if (!values || &values->get_mapping() != &mapping || !(values->get_quadrature() == quadrature))
        {
          auto evaluator = std::make_unique<Values>(mapping, *field.element, quadrature, field.flags);
          values = evaluator.get();
          field.evaluator = std::move(evaluator);
        }
      // Coefficient DoF indices are obtained from this owner on the identical
      // geometric cell. An interior-face consumer must apply this lookup to
      // each trace's own cell, including coarse/fine neighbors.
      const auto cell = reference.get_cell();
      const auto source = cell->as_dof_handler_iterator(owner);
      if constexpr (std::is_same_v<Values, dealii::FEFaceValues<dim, spacedim>>)
        values->reinit(source, *face);
      else
        values->reinit(source);
      return *values;
    }

    template <typename Values>
    void
    prepare(const Values &values, const std::optional<unsigned int> face)
    {
      for (std::size_t i = 0; i < form.inputs.size(); ++i)
        if (form.inputs[i].source == Source::cell_diameter)
          input[i] = values.get_cell()->diameter();

      if (!sample_rows.empty())
        {
          if (face)
            throw std::invalid_argument("quadrature coefficients require cell integration");
          const auto &points = values.get_quadrature().get_points();
          const auto cell = values.get_cell();
          const auto cell_index = cell->active_cell_index();
          for (std::size_t i = 0; i < sample_rows.size(); ++i)
            {
              const auto &samples = form.quadrature_coefficients[i];
              if (cell->reference_cell() != samples.reference_cell ||
                  points.size() != samples.points.size())
                throw std::invalid_argument("quadrature coefficient rule does not match the assembly rule");
              for (std::size_t q = 0; q < points.size(); ++q)
                for (unsigned int axis = 0; axis < dim; ++axis)
                  if (points[q][axis] != samples.points[q][axis])
                    throw std::invalid_argument(
                      "quadrature coefficient points or order do not match the assembly rule");
              const auto row = std::lower_bound(samples.cells.begin(), samples.cells.end(), cell_index);
              if (row == samples.cells.end() || *row != cell_index)
                throw std::invalid_argument("quadrature coefficient has no samples for the assembly cell");
              sample_rows[i] = samples.values.data() +
                (row - samples.cells.begin()) * points.size() * samples.components;
            }
        }

      for (auto &field : fields)
        {
          if (field.flags == dealii::update_default)
            continue;
          const auto &evaluator = coefficient_values(field, values, face);
          for (unsigned int component = 0; component < field.component.size(); ++component)
            {
              auto &samples = field.component[component];
              if (!samples.values && !samples.gradients && !samples.hessians)
                continue;
              const auto &view = evaluator[dealii::FEValuesExtractors::Scalar(component)];
              if (samples.values)
                {
                  samples.values->resize(evaluator.n_quadrature_points);
                  view.get_function_values(field.values, *samples.values);
                }
              if (samples.gradients)
                {
                  samples.gradients->resize(evaluator.n_quadrature_points);
                  view.get_function_gradients(field.values, *samples.gradients);
                }
              if (samples.hessians)
                {
                  samples.hessians->resize(evaluator.n_quadrature_points);
                  view.get_function_hessians(field.values, *samples.hessians);
                }
            }
        }
    }

    int
    evaluate_point(const dealii::FEValuesBase<dim, spacedim> &values,
                   const unsigned int q, double *out)
    {
      for (std::size_t i = 0; i < form.inputs.size(); ++i)
        {
          const auto &[source, index, component, axis, second_axis] = form.inputs[i];
          switch (source)
            {
              case Source::coordinate:
                input[i] = values.quadrature_point(q)[index];
                break;
              case Source::normal:
                input[i] = values.normal_vector(q)[index];
                break;
              case Source::value:
                input[i] = (*fields[index].component[component].values)[q];
                break;
              case Source::gradient:
                input[i] = (*fields[index].component[component].gradients)[q][axis];
                break;
              case Source::hessian:
                input[i] = (*fields[index].component[component].hessians)[q][axis][second_axis];
                break;
              case Source::quadrature_sample:
                input[i] = sample_rows[index][
                  q * form.quadrature_coefficients[index].components + component];
                break;
              case Source::constant:
              case Source::cell_diameter:
                break;
            }
        }
      return form.point(input.data(), out);
    }

    using Source = typename KernelForm::Source;


    const KernelForm         &form;
    std::vector<double>       input;
    std::vector<Field>        fields;
    std::vector<const double *> sample_rows;
    assembly::CellTensor     tensor;
  };

  template <int dim>
  dealii::Quadrature<dim>
  checked_rule(const dealii::ReferenceCell<dim> &integration_cell,
               const unsigned int n)
  {
    if (n == 0)
      throw std::invalid_argument("quadrature order must be positive");
    return resolve_quadrature(
      integration_cell, {QuadratureRule::Named{QuadratureRule::Kind::gauss, n}});
  }
} // namespace py_dealii::assembly

#endif
