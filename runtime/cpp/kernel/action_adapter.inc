// Included in the binding translation unit to share its checked kernel loader,
// layout and constraint types. This adapter currently accepts scalar 2D Q spaces.
std::vector<double>
apply_matrix_free(const DofLayout &layout, const Mapping &mapping,
                  const unsigned int n, const KernelForm &form,
                  const SystemConstraints &constraints,
                  const unsigned int direction_index,
                  const std::vector<double> &source)
{
  check_constraints(layout, constraints);
  const auto &dofs = layout.native();
  if (form.layout.rank != 1 || dofs.get_fe().n_components() != 1 ||
      direction_index >= form.coefficients.size())
    throw std::invalid_argument("MatrixFree adapter requires a scalar directional residual");
  checked_rule(n);
  const auto batch_kernel = form.batch();
  CellFormLayout action_layout = form.layout;
  action_layout.rank = 2;
  std::vector<int> direction_slots(form.inputs.size(), -1);
  for (std::size_t i = 0; i < form.inputs.size(); ++i)
    {
      const auto &input = form.inputs[i];
      if (input.source != KernelForm::Source::constant &&
          input.source != KernelForm::Source::coordinate &&
          input.index == direction_index)
        {
          direction_slots[i] = action_layout.trial_slots.size();
          action_layout.trial_slots.push_back(
            input.source == KernelForm::Source::value ? BasisSlot::value(0) :
            BasisSlot::gradient(0, input.source == KernelForm::Source::dx ? 0 : 1));
        }
    }
  if (action_layout.trial_slots.empty())
    throw std::invalid_argument("directional residual has no direction inputs");
  using Action = action::MatrixFreeAction<2, 1, BasisSlot>;
  Action op(dofs, mapping, dealii::QGauss<1>(n), constraints.constraints,
            action_layout, form.flags);
  using Evaluation = Action::Evaluation;
  using Number = Action::Number;
  std::vector<Vector> fields;
  std::vector<std::unique_ptr<Evaluation>> samples;
  for (std::size_t i = 0; i < form.coefficients.size(); ++i)
    {
      fields.push_back(to_native(form.coefficients[i], dofs.n_dofs()));
      samples.push_back(std::make_unique<Evaluation>(op.data()));
    }
  Evaluation *geometry = nullptr;
  unsigned int current_batch = 0;
  const auto width = Number::size();
  const auto ni = form.inputs.size(), no = form.layout.test_slots.size();
  std::vector<double> packed(width * ni), output(width * no);
  std::vector<unsigned char> mask(width);
  Vector destination;
  op.apply(to_native(source, dofs.n_dofs()), destination,
    [&](Evaluation &phi, unsigned int batch, unsigned int) {
      geometry = &phi;
      current_batch = batch;
      for (std::size_t i = 0; i < samples.size(); ++i)
        if (i != direction_index)
          {
            samples[i]->reinit(batch);
            // Physical coefficients keep their actual current prescribed values.
            samples[i]->read_dof_values_plain(fields[i]);
            samples[i]->evaluate(dealii::EvaluationFlags::values |
                                 dealii::EvaluationFlags::gradients);
          }
    },
    [&](unsigned int q, const std::vector<Number> &direction,
        Number *result, unsigned int active) {
      for (unsigned int lane = 0; lane < width; ++lane)
        {
          mask[lane] = lane < active;
          if (lane >= active)
            continue; // The ABI never evaluates padding, including nonlinear inputs.
          for (std::size_t i = 0; i < ni; ++i)
            {
              const auto &input = form.inputs[i];
              double value;
              if (direction_slots[i] >= 0)
                value = direction[direction_slots[i]][lane];
              else if (input.source == KernelForm::Source::constant)
                value = form.constants[input.index];
              else if (input.source == KernelForm::Source::coordinate)
                value = geometry->quadrature_point(q)[input.index][lane];
              else if (input.source == KernelForm::Source::value)
                value = samples[input.index]->get_value(q)[lane];
              else
                value = samples[input.index]->get_gradient(q)
                  [input.source == KernelForm::Source::dx ? 0 : 1][lane];
              packed[lane * ni + i] = value;
            }
        }
      const int status = batch_kernel(width, mask.data(), packed.data(), output.data());
      if (status)
        throw PointwiseEvaluationError(
          "Directional kernel failed in batch " + std::to_string(current_batch) +
          " at quadrature point " + std::to_string(q) + " in lane " +
          std::to_string(status - 1));
      for (std::size_t s = 0; s < no; ++s)
        for (unsigned int lane = 0; lane < width; ++lane)
          result[s][lane] = output[lane * no + s];
      return 0;
    });
  return to_list(destination);
}
