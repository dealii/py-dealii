#ifndef PY_DEALII_MATRIX_FREE_ACTION_H
#define PY_DEALII_MATRIX_FREE_ACTION_H

#include "action/scalar_action.h"

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>

#include <type_traits>

namespace py_dealii::action {
/** Serial cell action for FE_Q, repeated FE_Q, or scalar P1/P2 triangles.
 *
 * prepare(evaluation, batch, active_lanes) runs after gather/evaluate and may
 * sample state separately using another FEEvaluation on data(). evaluate(q,
 * direction_slots, output_slots, active_lanes) returns a status, overwriting
 * every test slot. Slot entries are VectorizedArray<double>. Only active lanes
 * are meaningful; padding direction lanes repeat lane zero to avoid invalid
 * nonlinear operations. Callbacks must similarly sanitize padded state/input
 * lanes before evaluating nonlinear expressions. No JxW belongs in callbacks.
 *
 * The callbacks are native callable boundaries for a future compiled kernel
 * adapter. Nonzero status throws with batch/point context; discard output on
 * failure. Use apply_scalar_action to select the FEValues path explicitly.
 * Rebuild this object after changing mesh, mapping, DoFs or constraints.
 */
template <int dim, int n_components, typename Slot> class MatrixFreeAction {
public:
  using Number = dealii::VectorizedArray<double>;
  using Evaluation = dealii::FEEvaluation<dim, -1, 0, n_components, double>;

  MatrixFreeAction(
      const dealii::DoFHandler<dim> &dofs, const dealii::Mapping<dim> &mapping,
      const dealii::Quadrature<1> &quadrature,
      const dealii::AffineConstraints<double> &state_constraints,
      const assembly::BasicCellFormLayout<Slot> &form,
      const dealii::UpdateFlags coefficient_flags = dealii::update_default)
      : form_(form), size_(dofs.n_dofs()) {
    const auto &fe = dofs.get_fe();
    if (fe.n_base_elements() != 1 ||
        dynamic_cast<const dealii::FE_Q<dim> *>(&fe.base_element(0)) == nullptr)
      throw std::invalid_argument(
          "MatrixFree action with line quadrature requires copies of FE_Q");
    initialize(dofs, mapping, quadrature, state_constraints, coefficient_flags);
  }

  template <int qdim,
            std::enable_if_t<qdim == 2 && dim == 2 && n_components == 1, int> = 0>
  MatrixFreeAction(
      const dealii::DoFHandler<dim> &dofs, const dealii::Mapping<dim> &mapping,
      const dealii::Quadrature<qdim> &quadrature,
      const dealii::AffineConstraints<double> &state_constraints,
      const assembly::BasicCellFormLayout<Slot> &form,
      const dealii::UpdateFlags coefficient_flags = dealii::update_default)
      : form_(form), size_(dofs.n_dofs()) {
    const auto &fe = dofs.get_fe();
    if (dynamic_cast<const dealii::FE_SimplexP<dim> *>(&fe) == nullptr ||
        (fe.degree != 1 && fe.degree != 2) || quadrature.is_tensor_product())
      throw std::invalid_argument(
          "Triangle MatrixFree action requires scalar FE_SimplexP of degree 1 or 2 "
          "and simplex quadrature");
    initialize(dofs, mapping, quadrature, state_constraints, coefficient_flags);
  }

  const dealii::MatrixFree<dim, double> &data() const { return data_; }

  template <typename Prepare, typename Evaluate>
  void apply(const dealii::Vector<double> &source,
             dealii::Vector<double> &destination, Prepare &&prepare,
             Evaluate &&evaluate) const {
    if (source.size() != size_)
      throw std::invalid_argument("MatrixFree direction must have full DoF size");
    // Copy before zeroing destination permits aliasing. Gather uses homogeneous
    // constraints, so prescribed source entries are ignored without lifting.
    const dealii::Vector<double> direction(source);
    destination.reinit(size_);
    Evaluation phi(data_);
    const auto trial_flags = flags(form_.trial_slots);
    const auto test_flags = flags(form_.test_slots);
    std::vector<Number> slots(form_.trial_slots.size());
    std::vector<Number> output(form_.test_slots.size());
    for (unsigned int batch = 0; batch < data_.n_cell_batches(); ++batch) {
      const auto active = data_.n_active_entries_per_cell_batch(batch);
      phi.reinit(batch);
      phi.gather_evaluate(direction, trial_flags);
      prepare(phi, batch, active);
      for (unsigned int q = 0; q < phi.n_q_points; ++q) {
        for (std::size_t s = 0; s < slots.size(); ++s) {
          const auto axis = assembly::detail::derivative_axis(form_.trial_slots[s]);
          if constexpr (n_components == 1)
            slots[s] = axis ? phi.get_gradient(q)[*axis] : phi.get_value(q);
          else {
            const auto c = component(form_.trial_slots[s]);
            slots[s] = axis ? phi.get_gradient(q)[c][*axis] : phi.get_value(q)[c];
          }
          for (unsigned int lane = active; lane < Number::size(); ++lane)
            slots[s][lane] = slots[s][0];
        }
        const int status = evaluate(q, slots, output.data(), active);
        if (status != 0)
          throw std::runtime_error("Directional kernel failed in batch " +
                                   std::to_string(batch) + " at quadrature point " +
                                   std::to_string(q) + " with status " +
                                   std::to_string(status));
        typename Evaluation::value_type value = {};
        typename Evaluation::gradient_type gradient = {};
        for (std::size_t s = 0; s < output.size(); ++s) {
          // Inactive outputs must not propagate NaNs through integration.
          for (unsigned int lane = active; lane < Number::size(); ++lane)
            output[s][lane] = 0.;
          const auto axis = assembly::detail::derivative_axis(form_.test_slots[s]);
          if constexpr (n_components == 1) {
            if (axis)
              gradient[*axis] += output[s];
            else
              value += output[s];
          } else {
            const auto c = component(form_.test_slots[s]);
            if (axis)
              gradient[c][*axis] += output[s];
            else
              value[c] += output[s];
          }
        }
        if (test_flags & dealii::EvaluationFlags::values)
          phi.submit_value(value, q);
        if (test_flags & dealii::EvaluationFlags::gradients)
          phi.submit_gradient(gradient, q);
      }
      phi.integrate_scatter(test_flags, destination);
    }
    increments_.set_zero(destination);
  }

private:
  template <int qdim>
  void initialize(
      const dealii::DoFHandler<dim> &dofs, const dealii::Mapping<dim> &mapping,
      const dealii::Quadrature<qdim> &quadrature,
      const dealii::AffineConstraints<double> &state_constraints,
      const dealii::UpdateFlags coefficient_flags) {
    assembly::detail::validate<dim>(form_);
    assembly::detail::validate_components(form_, dofs.get_fe().n_components());
    if (form_.rank != 2 || !state_constraints.is_closed() ||
        dofs.get_fe().n_components() != n_components)
      throw std::invalid_argument(
          "MatrixFree action requires rank two, matching components and closed constraints");
    increments_.copy_from(state_constraints);
    for (const auto &line : state_constraints.get_lines())
      increments_.set_inhomogeneity(line.index, 0.0);
    typename dealii::MatrixFree<dim, double>::AdditionalData options;
    options.tasks_parallel_scheme =
        dealii::MatrixFree<dim, double>::AdditionalData::none;
    options.mapping_update_flags = dealii::update_JxW_values | coefficient_flags;
    data_.reinit(mapping, dofs, increments_, quadrature, options);
  }

  static unsigned int component(const assembly::BasisSlot &slot) {
    return slot.component;
  }
  static unsigned int component(assembly::ScalarSlot) { return 0; }
  static dealii::EvaluationFlags::EvaluationFlags
  flags(const std::vector<Slot> &slots) {
    auto result = dealii::EvaluationFlags::nothing;
    for (const auto slot : slots)
      result |= assembly::detail::derivative_axis(slot)
                    ? dealii::EvaluationFlags::gradients
                    : dealii::EvaluationFlags::values;
    return result;
  }

  assembly::BasicCellFormLayout<Slot> form_;
  dealii::types::global_dof_index size_;
  dealii::AffineConstraints<double> increments_;
  dealii::MatrixFree<dim, double> data_;
};
template <int dim>
using MatrixFreeScalarAction = MatrixFreeAction<dim, 1, assembly::ScalarSlot>;

/** Vector action on FESystem(FE_Q, n_components), using component/axis slots. */
template <int dim, int n_components>
using MatrixFreeVectorAction = MatrixFreeAction<dim, n_components, assembly::BasisSlot>;
} // namespace py_dealii::action
#endif
