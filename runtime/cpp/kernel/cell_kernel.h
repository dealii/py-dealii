#ifndef PY_DEALII_CELL_KERNEL_H
#define PY_DEALII_CELL_KERNEL_H

#include "discretization/quadrature_rule.h"

#include "assembly/cell_assembly.h"

#include <deal.II/base/quadrature.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/grid/reference_cell.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <vector>

namespace py_dealii::assembly
{
  template <int dim, int spacedim, typename KernelForm>
  class KernelEvaluation
  {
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
    {
      if (!dofs && (form.layout.rank != 0 || !fields.empty()))
        throw std::invalid_argument("geometry-only assembly requires a rank-zero form without fields");
      if (form.flags & dealii::update_hessians)
        if (!dofs || !affine_cell || dim != 2 || spacedim != 2 ||
            !dynamic_cast<const dealii::FE_Q<dim, spacedim> *>(&dofs->get_fe()))
          throw std::invalid_argument(
            "Physical coefficient Hessians require scalar FE_Q on planar affine quadrilateral cells");

      const auto n_components = dofs ? dofs->get_fe().n_components() : 0;
      for (std::size_t i = 0; i < fields.size(); ++i)
        {
          const auto &coefficient = form.coefficients[i];
          if (coefficient.size() != dofs->n_dofs())
            throw std::invalid_argument("the vector length does not match the layout");
          fields[i].values.reinit(dofs->n_dofs());
          std::copy(coefficient.begin(), coefficient.end(), fields[i].values.begin());
          fields[i].component.resize(n_components);
        }

      for (std::size_t i = 0; i < form.inputs.size(); ++i)
        {
          const auto &[source, index, component, axis, second_axis] = form.inputs[i];
          if (source == Source::constant)
            input[i] = form.constants[index];
          else if (source == Source::value || source == Source::gradient ||
                   source == Source::hessian)
            {
              if (component >= n_components)
                throw std::invalid_argument("coefficient component exceeds element value shape");
              auto &samples = fields[index].component[component];
              if (source == Source::value)
                samples.values.emplace();
              else if (source == Source::gradient)
                samples.gradients.emplace();
              else
                samples.hessians.emplace();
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

    const assembly::CellTensor &
    assemble(const dealii::FEValuesBase<dim, spacedim> &values,
             const std::optional<unsigned int> face = std::nullopt)
    {
      prepare(values);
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
    void
    prepare(const dealii::FEValuesBase<dim, spacedim> &values)
    {
      for (std::size_t i = 0; i < form.inputs.size(); ++i)
        if (form.inputs[i].source == Source::cell_diameter)
          input[i] = values.get_cell()->diameter();

      for (auto &field : fields)
        for (unsigned int component = 0; component < field.component.size();
             ++component)
          {
            auto &samples = field.component[component];
            if (!samples.values && !samples.gradients && !samples.hessians)
              continue;
            const auto &view = values[dealii::FEValuesExtractors::Scalar(component)];
            if (samples.values)
              {
                samples.values->resize(values.n_quadrature_points);
                view.get_function_values(field.values, *samples.values);
              }
            if (samples.gradients)
              {
                samples.gradients->resize(values.n_quadrature_points);
                view.get_function_gradients(field.values, *samples.gradients);
              }
            if (samples.hessians)
              {
                samples.hessians->resize(values.n_quadrature_points);
                view.get_function_hessians(field.values, *samples.hessians);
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
              case Source::constant:
              case Source::cell_diameter:
                break;
            }
        }
      return form.point(input.data(), out);
    }

    using Source = typename KernelForm::Source;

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
    };

    const KernelForm         &form;
    std::vector<double>       input;
    std::vector<Field>        fields;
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
