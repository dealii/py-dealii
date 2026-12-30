#ifndef PY_DEALII_QUADRATURE_RULE_H
#define PY_DEALII_QUADRATURE_RULE_H

#include <deal.II/base/quadrature.h>
#include <deal.II/grid/reference_cell.h>

#include <memory>
#include <stdexcept>
#include <variant>
#include <vector>

namespace py_dealii
{
  struct QuadratureRule
  {
    enum class Kind
    {
      gauss,
      lobatto,
      midpoint,
      trapezoid,
      simpson
    };

    struct Named
    {
      Kind kind;
      unsigned int n = 0;
    };

    struct Explicit
    {
      unsigned int integration_dimension;
      std::vector<double> points; // Point-major order.
      std::vector<double> weights;
    };

    struct Iterated
    {
      std::shared_ptr<const QuadratureRule> base;
      unsigned int repeats;
    };

    std::variant<Named, Explicit, Iterated> data;
  };

  // dim is the integration dimension. The result owns its reference points and
  // weights. Callers apply the physical measure separately.
  template <int dim>
  dealii::Quadrature<dim>
  resolve_quadrature(const dealii::ReferenceCell<dim> &entity,
                     const QuadratureRule &rule);

  template <int dim>
  dealii::Quadrature<dim - 1>
  resolve_face_quadrature(const dealii::ReferenceCell<dim> &cell,
                         const unsigned int face,
                         const QuadratureRule &rule)
  {
    if (cell == dealii::ReferenceCells::Invalid<dim> || face >= cell.n_faces())
      throw std::invalid_argument("invalid parent reference cell or face index");
    return resolve_quadrature(cell.face_reference_cell(face), rule);
  }
} // namespace py_dealii

#endif
