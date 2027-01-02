#ifndef PY_DEALII_PARTICLES_H
#define PY_DEALII_PARTICLES_H

namespace nanobind
{
  class module_;
}

namespace py_dealii
{
  void register_particles(nanobind::module_ &);
}

#endif
