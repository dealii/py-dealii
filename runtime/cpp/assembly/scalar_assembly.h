#ifndef PY_DEALII_SCALAR_ASSEMBLY_H
#define PY_DEALII_SCALAR_ASSEMBLY_H

#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace py_dealii::assembly
{
  enum class ScalarSlot
  {
    value,
    dx,
    dy,
    dz
  };

  struct ScalarFormLayout
  {
    unsigned int            rank;
    std::vector<ScalarSlot> test_slots;
    std::vector<ScalarSlot> trial_slots;
  };

  /**
   * Return the basis and integration data required by this form. Add any
   * coefficient and coordinate flags before constructing FEValues.
   */
  inline dealii::UpdateFlags
  scalar_update_flags(const ScalarFormLayout &form)
  {
    auto flags = dealii::update_JxW_values;
    for (const auto *slots : {&form.test_slots, &form.trial_slots})
      for (const auto slot : *slots)
        flags |= (slot == ScalarSlot::value ? dealii::update_values :
                                              dealii::update_gradients);
    return flags;
  }

  namespace detail
  {
    inline unsigned int
    derivative_axis(const ScalarSlot slot)
    {
      switch (slot)
        {
          case ScalarSlot::dx:
            return 0;
          case ScalarSlot::dy:
            return 1;
          case ScalarSlot::dz:
            return 2;
          default:
            throw std::invalid_argument("Invalid scalar gradient slot");
        }
    }

    template <int dim>
    void
    validate(const ScalarFormLayout &form)
    {
      if (form.rank > 2 || form.test_slots.empty() != (form.rank == 0) ||
          form.trial_slots.empty() != (form.rank < 2))
        throw std::invalid_argument("Basis slots do not match the form rank");

      for (const auto *slots : {&form.test_slots, &form.trial_slots})
        for (const auto slot : *slots)
          if (slot != ScalarSlot::value && derivative_axis(slot) >= dim)
            throw std::invalid_argument("Scalar basis slot exceeds cell dimension");
    }

    template <int dim>
    double
    sample(const dealii::FEValuesBase<dim> &values,
           const unsigned int              dof,
           const unsigned int              q,
           const ScalarSlot                slot)
    {
      if (slot == ScalarSlot::value)
        return values.shape_value(dof, q);
      return values.shape_grad(dof, q)[derivative_axis(slot)];
    }
  } // namespace detail

  /**
   * A cell result and reusable quadrature scratch storage. Pass a separate
   * instance to each concurrent cell loop.
   */
  class ScalarCellTensor
  {
  public:
    double                     functional = 0.0;
    dealii::Vector<double>     vector;
    dealii::FullMatrix<double> matrix;

  private:
    std::vector<double> point_result;
    std::vector<double> test_values;
    std::vector<double> trial_values;

    template <int dim, typename Evaluate>
    friend void assemble_scalar_cell(const dealii::FEValuesBase<dim> &,
                                     const ScalarFormLayout &,
                                     Evaluate &&,
                                     ScalarCellTensor &);
  };

  /**
   * Assemble one rank-zero, rank-one or rank-two tensor on a reinitialized
   * FEValues object. Rank two uses the same scalar element for test and trial.
   *
   * Call evaluate(q, out) exactly once for each quadrature point, in FEValues
   * order. A successful callback writes every output slot and returns zero.
   * For rank two, out holds a row-major array with test slots as rows.
   * Nonzero status raises an exception with the failing point index before
   * reading any outputs at that point. On failure discard the cell result.
   */
  template <int dim, typename Evaluate>
  void
  assemble_scalar_cell(const dealii::FEValuesBase<dim> &values,
                       const ScalarFormLayout         &form,
                       Evaluate                      &&evaluate,
                       ScalarCellTensor              &result)
  {
    detail::validate<dim>(form);
    if (values.get_fe().n_components() != 1)
      throw std::invalid_argument("Scalar assembly requires a scalar finite element");

    const unsigned int n_dofs = values.get_fe().n_dofs_per_cell();
    const auto n_test = form.test_slots.size(), n_trial = form.trial_slots.size();

    result.functional = 0.0;
    result.vector.reinit(form.rank == 1 ? n_dofs : 0);
    result.matrix.reinit(form.rank == 2 ? n_dofs : 0,
                         form.rank == 2 ? n_dofs : 0);
    result.point_result.resize(form.rank == 0 ? 1 :
                                               n_test * (form.rank == 2 ? n_trial : 1));
    result.test_values.resize(n_dofs * n_test);
    result.trial_values.resize(n_trial);

    for (const auto q : values.quadrature_point_indices())
      {
        const int status = evaluate(q, result.point_result.data());
        if (status != 0)
          throw std::runtime_error("Pointwise kernel failed at quadrature point " +
                                   std::to_string(q) + " with status " +
                                   std::to_string(status));

        const double weight = values.JxW(q);
        if (form.rank == 0)
          {
            result.functional += weight * result.point_result[0];
            continue;
          }

        for (unsigned int i = 0; i < n_dofs; ++i)
          for (std::size_t row = 0; row < n_test; ++row)
            result.test_values[i * n_test + row] =
              detail::sample(values, i, q, form.test_slots[row]);

        if (form.rank == 1)
          {
            for (unsigned int i = 0; i < n_dofs; ++i)
              for (std::size_t row = 0; row < n_test; ++row)
                result.vector(i) += weight * result.test_values[i * n_test + row] *
                                    result.point_result[row];
            continue;
          }

        for (unsigned int j = 0; j < n_dofs; ++j)
          {
            for (std::size_t col = 0; col < n_trial; ++col)
              result.trial_values[col] =
                detail::sample(values, j, q, form.trial_slots[col]);
            for (std::size_t row = 0; row < n_test; ++row)
              {
                double action = 0.0;
                for (std::size_t col = 0; col < n_trial; ++col)
                  action += result.point_result[row * n_trial + col] *
                            result.trial_values[col];
                for (unsigned int i = 0; i < n_dofs; ++i)
                  result.matrix(i, j) += weight * result.test_values[i * n_test + row] *
                                         action;
              }
          }
      }
  }
} // namespace py_dealii::assembly

#endif
