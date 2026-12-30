#ifndef PY_DEALII_SPARSITY_PATTERNS_H
#define PY_DEALII_SPARSITY_PATTERNS_H

namespace nanobind
{
  class module_;
}

namespace py_dealii
{
  void
  register_sparsity_patterns(nanobind::module_ &module);
}

#endif
