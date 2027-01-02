// Included in the pair-specific assembly bindings to share its checked kernel loader,
// layout and constraint types. Triangle P1/P2 and quadrilateral Q1/Q2 spaces
// share the batch ABI, with component-aware slots for state and direction.
template <int n_components>
static std::vector<double>
apply_matrix_free_components(const DofLayout &layout, const Mapping &mapping,
                  const unsigned int n, const KernelForm &form,
                  const SystemConstraints &constraints,
                  const unsigned int direction_index,
                  const std::vector<double> &source)
{
  check_constraints(layout, constraints);
  const auto &dofs = layout.native();
  if (form.flags & dealii::update_normal_vectors)
    throw std::invalid_argument("Facet normals require an exterior face");
  if (form.layout.rank != 1 || dofs.get_fe().n_components() != n_components ||
      direction_index >= form.coefficients.size())
    throw std::invalid_argument("MatrixFree adapter requires a compatible directional residual");
  assembly::detail::validate_components(form.layout, n_components);
  const auto batch_kernel = form.batch();
  CellFormLayout action_layout = form.layout;
  action_layout.rank = 2;
  std::vector<int> direction_slots(form.inputs.size(), -1);
  for (std::size_t i = 0; i < form.inputs.size(); ++i)
    {
      const auto &input = form.inputs[i];
      if (input.source == KernelForm::Source::cell_diameter)
        throw std::invalid_argument("CellDiameter is unsupported in MatrixFree actions");
      if (input.source == KernelForm::Source::material)
        throw std::invalid_argument("MaterialCoefficient is unsupported in MatrixFree actions");
      if (input.source != KernelForm::Source::constant &&
          input.source != KernelForm::Source::coordinate &&
          input.component >= n_components)
        throw std::invalid_argument("coefficient component exceeds element value shape");
      if (input.source != KernelForm::Source::constant &&
          input.source != KernelForm::Source::coordinate &&
          input.index == direction_index)
        {
          direction_slots[i] = action_layout.trial_slots.size();
          action_layout.trial_slots.push_back(
            input.source == KernelForm::Source::value ? BasisSlot::value(input.component) :
            BasisSlot::gradient(input.component,
                                input.axis));
        }
    }
  if (action_layout.trial_slots.empty())
    throw std::invalid_argument("directional residual has no direction inputs");
  using Action = action::MatrixFreeAction<dim, n_components, BasisSlot>;
  const auto op = [&]() {
    if constexpr (n_components == 1)
      {
        const auto cell = layout.triangulation()->native_reference_cell();
        if (cell == dealii::ReferenceCells::Triangle)
          return Action(dofs, mapping, checked_rule(cell, n),
                        constraints.constraints, action_layout, form.flags);
      }
    return Action(dofs, mapping, checked_rule(dealii::ReferenceCells::Line, n),
                  constraints.constraints, action_layout, form.flags);
  }();
  using Evaluation = typename Action::Evaluation;
  using Number = typename Action::Number;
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
  // Padding is deliberately invalid: only active lanes may enter the kernel.
  std::vector<double> packed(width * ni, std::numeric_limits<double>::quiet_NaN());
  std::vector<double> output(width * no);
  std::vector<unsigned char> mask(width);
  Vector destination;
  op.apply(to_native(source, dofs.n_dofs()), destination,
    [&](Evaluation &phi, unsigned int batch, unsigned int) {
      geometry = &phi;
      current_batch = batch;
      // A partial batch may follow a full one; discard its previous samples.
      std::fill(packed.begin(), packed.end(), std::numeric_limits<double>::quiet_NaN());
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
                {
                  if constexpr (n_components == 1)
                    value = samples[input.index]->get_value(q)[lane];
                  else
                    value = samples[input.index]->get_value(q)[input.component][lane];
                }
              else
                {
                  if constexpr (n_components == 1)
                    value = samples[input.index]->get_gradient(q)[input.axis][lane];
                  else
                    value = samples[input.index]->get_gradient(q)[input.component][input.axis][lane];
                }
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

static std::vector<double>
apply_matrix_free(const DofLayout &layout, const Mapping &mapping,
                  const unsigned int n, const KernelForm &form,
                  const SystemConstraints &constraints,
                  const unsigned int direction_index,
                  const std::vector<double> &source)
{
  if (!form.coefficient_layouts.empty())
    throw std::invalid_argument("MatrixFree coefficients must use the operator's DoF handler");
  const auto &mesh = *layout.triangulation();
  const auto cell = mesh.native_reference_cell();
  const auto components = layout.native().get_fe().n_components();
  if (cell == dealii::ReferenceCells::Triangle)
    {
      if (components != 1)
        throw std::invalid_argument("Triangle MatrixFree action requires a scalar P1/P2 space");
      // MatrixFree mapping setup also looks up a face rule for cell-only
      // actions. deal.II recognizes QGaussSimplex orders 1 through 4 there.
      if (n > 4)
        throw std::invalid_argument(
          "Triangle MatrixFree action supports QGauss orders 1 through 4. "
          "Use method='fe_values' for higher orders.");
    }
  else if (!cell.is_hyper_cube())
    throw std::invalid_argument("MatrixFree action requires triangles or quadrilaterals");
  mesh.validate_mapping(mapping);
  switch (components)
    {
      case 1:
        return apply_matrix_free_components<1>(layout, mapping, n, form,
                                               constraints, direction_index, source);
      case 2:
        return apply_matrix_free_components<2>(layout, mapping, n, form,
                                               constraints, direction_index, source);
      default:
        throw std::invalid_argument("MatrixFree adapter requires one or two components");
    }
}
