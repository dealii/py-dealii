#ifndef PY_DEALII_FE_POINT_EVALUATION_H
#define PY_DEALII_FE_POINT_EVALUATION_H

namespace nanobind
{
  class module_;
}

namespace py_dealii
{
  void register_fe_point_evaluation(nanobind::module_ &);
}

#endif
