#ifndef PY_DEALII_CELL_KERNEL_H
#define PY_DEALII_CELL_KERNEL_H

#include "assembly/cell_assembly.h"

#include <deal.II/base/quadrature.h>
#include <deal.II/grid/reference_cell.h>

#include <algorithm>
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
                     const unsigned int n_q_points)
      : form(form)
      , input(form.inputs.size())
      , fields(form.coefficients.size())
    {
      const auto n_components = dofs.get_fe().n_components();
      for (std::size_t i = 0; i < fields.size(); ++i)
        {
          const auto &coefficient = form.coefficients[i];
          if (coefficient.size() != dofs.n_dofs())
            throw std::invalid_argument("the vector length does not match the layout");
          fields[i].values.reinit(dofs.n_dofs());
          std::copy(coefficient.begin(), coefficient.end(), fields[i].values.begin());
          fields[i].component.resize(n_components);
        }

      for (std::size_t i = 0; i < form.inputs.size(); ++i)
        {
          const auto &[source, index, component, axis] = form.inputs[i];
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

    static dealii::UpdateFlags
    update_flags(const KernelForm &form)
    {
      return assembly::basis_update_flags(form.layout) | form.flags;
    }

    const assembly::CellTensor &
    assemble(const dealii::FEValues<dim, spacedim> &values)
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
            "Cell " + values.get_cell()->id().to_string() + ": " + error.what());
        }
      return tensor;
    }

  private:
    void
    prepare(const dealii::FEValues<dim, spacedim> &values)
    {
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
    evaluate_point(const dealii::FEValues<dim, spacedim> &values, const unsigned int q, double *out)
    {
      for (std::size_t i = 0; i < form.inputs.size(); ++i)
        {
          const auto &[source, index, component, axis] = form.inputs[i];
          switch (source)
            {
              case Source::coordinate:
                input[i] = values.quadrature_point(q)[index];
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

    using Source = typename KernelForm::Source;

    struct Samples
    {
      std::vector<double>               values;
      std::vector<dealii::Tensor<1, spacedim>> gradients;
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
    return integration_cell.get_gauss_type_quadrature(n);
  }
} // namespace py_dealii::assembly

#endif
