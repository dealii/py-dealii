#ifndef PY_DEALII_ERROR_NORMS_H
#define PY_DEALII_ERROR_NORMS_H

namespace nanobind
{
  class module_;
}

namespace py_dealii::assembly
{
  void register_error_norms(nanobind::module_ &module);
}

#endif
