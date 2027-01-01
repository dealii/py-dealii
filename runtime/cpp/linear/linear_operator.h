#ifndef PY_DEALII_LINEAR_OPERATOR_H
#define PY_DEALII_LINEAR_OPERATOR_H

#include <deal.II/lac/linear_operator.h>
#include <deal.II/lac/vector.h>

#include <functional>
#include <vector>

namespace nanobind
{
  class module_;
}

namespace py_dealii::linear
{
  using Vector = dealii::Vector<double>;
  using Index = Vector::size_type;
  using NativeOperator = dealii::LinearOperator<Vector>;

  class SerialOperator
  {
  public:
    using Action = std::function<void(Vector &, const Vector &)>;
    using Validate = std::function<void()>;

    SerialOperator(Index rows, Index columns, NativeOperator action, Validate validate);

    static SerialOperator from_actions(Index rows, Index columns, Action forward,
                                       Action transpose, Validate validate);

    Index rows() const { return range_size; }
    Index columns() const { return domain_size; }
    std::vector<double> apply(const std::vector<double> &source, bool transpose) const;
    SerialOperator transposed() const;
    SerialOperator compose(const SerialOperator &right) const;
    SerialOperator add(const SerialOperator &right) const;
    SerialOperator subtract(const SerialOperator &right) const;
    SerialOperator scale(double value) const;

  private:
    void check_same_shape(const SerialOperator &right) const;
    Validate combined_validation(const SerialOperator &right) const;

    Index range_size;
    Index domain_size;
    NativeOperator action;
    Validate validate;
  };

  void register_linear_operator(nanobind::module_ &module);
}

#endif
