#include "linear_operator.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace nb = nanobind;

namespace py_dealii::linear
{
  SerialOperator::SerialOperator(const Index rows, const Index columns, NativeOperator action,
                                 Validate validate)
    : range_size(rows)
    , domain_size(columns)
    , action(std::move(action))
    , validate(std::move(validate))
  {}

  SerialOperator
  SerialOperator::from_actions(const Index rows, const Index columns, Action forward,
                               Action transpose, Validate validate)
  {
    if (!forward || !transpose || !validate)
      throw std::invalid_argument("A serial operator requires forward and transpose actions");
    NativeOperator action;
    action.reinit_range_vector = [rows](Vector &v, bool omit_zeroing) {
      v.reinit(rows, omit_zeroing);
    };
    action.reinit_domain_vector = [columns](Vector &v, bool omit_zeroing) {
      v.reinit(columns, omit_zeroing);
    };
    action.vmult = std::move(forward);
    action.Tvmult = std::move(transpose);
    action.vmult_add = [apply = action.vmult](Vector &dst, const Vector &src) {
      Vector increment(dst.size());
      apply(increment, src);
      dst += increment;
    };
    action.Tvmult_add = [apply = action.Tvmult](Vector &dst, const Vector &src) {
      Vector increment(dst.size());
      apply(increment, src);
      dst += increment;
    };
    return SerialOperator(rows, columns, std::move(action), std::move(validate));
  }

  std::vector<double>
  SerialOperator::apply(const std::vector<double> &source, const bool transpose) const
  {
    if (source.size() != (transpose ? rows() : columns()))
      throw std::invalid_argument("operator vector length does not match the input space");
    validate();
    Vector input(source.size());
    if (!source.empty())
      std::copy(source.begin(), source.end(), input.begin());
    Vector result;
    if (transpose)
      {
        action.reinit_domain_vector(result, false);
        action.Tvmult(result, input);
      }
    else
      {
        action.reinit_range_vector(result, false);
        action.vmult(result, input);
      }
    if (result.size() == 0)
      return {};
    return {result.begin(), result.end()};
  }

  SerialOperator
  SerialOperator::transposed() const
  {
    return {columns(), rows(), dealii::transpose_operator(action), validate};
  }

  SerialOperator
  SerialOperator::compose(const SerialOperator &right) const
  {
    if (columns() != right.rows())
      throw std::invalid_argument("operator composition has incompatible shapes");
    return {rows(), right.columns(), action * right.action, combined_validation(right)};
  }

  void
  SerialOperator::check_same_shape(const SerialOperator &right) const
  {
    if (rows() != right.rows() || columns() != right.columns())
      throw std::invalid_argument("operators must have matching shapes");
  }

  SerialOperator::Validate
  SerialOperator::combined_validation(const SerialOperator &right) const
  {
    return [first = validate, second = right.validate] {
      first();
      second();
    };
  }

  SerialOperator
  SerialOperator::add(const SerialOperator &right) const
  {
    check_same_shape(right);
    return {rows(), columns(), action + right.action, combined_validation(right)};
  }

  SerialOperator
  SerialOperator::subtract(const SerialOperator &right) const
  {
    check_same_shape(right);
    return {rows(), columns(), action - right.action, combined_validation(right)};
  }

  SerialOperator
  SerialOperator::scale(const double value) const
  {
    if (!std::isfinite(value))
      throw std::invalid_argument("operator scaling must be finite");
    return {rows(), columns(), value * action, validate};
  }

  void
  register_linear_operator(nb::module_ &module)
  {
    nb::class_<SerialOperator>(module, "_SerialOperator")
      .def_prop_ro("rows", &SerialOperator::rows)
      .def_prop_ro("columns", &SerialOperator::columns)
      .def("apply", &SerialOperator::apply)
      .def("transpose", &SerialOperator::transposed)
      .def("compose", &SerialOperator::compose)
      .def("add", &SerialOperator::add)
      .def("subtract", &SerialOperator::subtract)
      .def("scale", &SerialOperator::scale);
  }
}
