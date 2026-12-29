#ifndef PY_DEALII_POINTWISE_EVALUATION_ERROR_H
#define PY_DEALII_POINTWISE_EVALUATION_ERROR_H

#include <stdexcept>

namespace py_dealii::assembly
{
  /**
   * Report a nonzero status from the numerical pointwise kernel.
   */
  class PointwiseEvaluationError : public std::runtime_error
  {
  public:
    using std::runtime_error::runtime_error;
  };
} // namespace py_dealii::assembly

#endif
