#ifndef PY_DEALII_MESH_MOTION_H
#define PY_DEALII_MESH_MOTION_H

#include <nanobind/nanobind.h>

namespace py_dealii
{
  template <int dim, int spacedim>
  void register_mesh_motion(nanobind::module_ &);
}

#endif
