#ifndef PY_DEALII_SERIAL_BLOCK_BINDINGS_H
#define PY_DEALII_SERIAL_BLOCK_BINDINGS_H

namespace nanobind
{
  class module_;
}

namespace py_dealii::linear
{
  void register_serial_block_algebra(nanobind::module_ &);
}

#endif
