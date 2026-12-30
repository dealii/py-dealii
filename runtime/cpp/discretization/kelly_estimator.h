#ifndef PY_DEALII_KELLY_ESTIMATOR_H
#define PY_DEALII_KELLY_ESTIMATOR_H

namespace nanobind
{
  class module_;
}

namespace py_dealii
{
  void
  register_kelly_estimator(nanobind::module_ &module);
}

#endif
