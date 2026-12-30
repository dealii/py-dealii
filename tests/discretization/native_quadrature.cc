#include "discretization/quadrature_rule.h"

#include <deal.II/base/quadrature_lib.h>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace
{
  using namespace dealii;
  using py_dealii::QuadratureRule;
  using Kind = QuadratureRule::Kind;
  using py_dealii::resolve_face_quadrature;
  using py_dealii::resolve_quadrature;

  void
  compare(const double actual, const double expected, const char *entry)
  {
    if (!(std::abs(actual - expected) < 2e-14))
      throw std::runtime_error(std::string(entry) + " mismatch");
  }

  template <int dim>
  void
  compare_rules(const Quadrature<dim> &actual, const Quadrature<dim> &expected)
  {
    if (actual.size() != expected.size())
      throw std::runtime_error("quadrature size mismatch");
    for (unsigned int q = 0; q < actual.size(); ++q)
      {
        compare(actual.weight(q), expected.weight(q), "reference weight");
        for (int d = 0; d < dim; ++d)
          compare(actual.point(q)[d], expected.point(q)[d], "reference point order");
      }
  }

  template <int dim>
  void
  check_moments(const Quadrature<dim> &rule, const double measure, const double linear)
  {
    double constant = 0.0;
    Point<dim> first_moment;
    for (unsigned int q = 0; q < rule.size(); ++q)
      {
        constant += rule.weight(q);
        for (int d = 0; d < dim; ++d)
          first_moment[d] += rule.weight(q) * rule.point(q)[d];
      }
    compare(constant, measure, "constant moment");
    for (int d = 0; d < dim; ++d)
      compare(first_moment[d], linear, "linear moment");
  }

  void
  check_named()
  {
    using namespace ReferenceCells;
    const auto gauss = [](const unsigned int n) {
      return QuadratureRule{QuadratureRule::Named{Kind::gauss, n}};
    };

    const auto interval = resolve_quadrature(Line, gauss(3));
    compare_rules(interval, QGauss<1>(3));
    check_moments(interval, 1, 0.5);

    const auto square = resolve_quadrature(Quadrilateral, gauss(3));
    compare_rules(square, QGauss<2>(3));
    check_moments(square, 1, 0.5);

    for (const unsigned int order : {1, 2, 3, 4, 5})
      {
        const auto triangle = resolve_quadrature(Triangle, gauss(order));
        compare_rules(triangle, QGaussSimplex<2>(order));
        check_moments(triangle, 0.5, 1.0 / 6);
      }

    const auto tetrahedron = resolve_quadrature(Tetrahedron, gauss(3));
    compare_rules(tetrahedron, QGaussSimplex<3>(3));
    check_moments(tetrahedron, 1.0 / 6, 1.0 / 24);
    compare_rules(resolve_face_quadrature(Tetrahedron, 0, gauss(3)), QGaussSimplex<2>(3));
    compare_rules(resolve_face_quadrature(Triangle, 0, gauss(3)), QGauss<1>(3));
    compare_rules(resolve_face_quadrature(Line, 0, gauss(3)), QGauss<0>(3));

    for (const auto face : Wedge.face_indices())
      {
        const auto actual = resolve_face_quadrature(Wedge, face, gauss(3));
        if (Wedge.face_reference_cell(face).is_simplex())
          compare_rules(actual, QGaussSimplex<2>(3));
        else
          compare_rules(actual, QGauss<2>(3));
      }

    const auto lobatto = resolve_quadrature(Hexahedron, {QuadratureRule::Named{Kind::lobatto, 4}});
    compare_rules(lobatto, QGaussLobatto<3>(4));
    check_moments(lobatto, 1, 0.5);

    const auto midpoint = resolve_quadrature(Quadrilateral, {QuadratureRule::Named{Kind::midpoint}});
    compare_rules(midpoint, QMidpoint<2>());
    check_moments(midpoint, 1, 0.5);
    const auto trapezoid = resolve_quadrature(Quadrilateral, {QuadratureRule::Named{Kind::trapezoid}});
    compare_rules(trapezoid, QTrapezoid<2>());
    check_moments(trapezoid, 1, 0.5);
    const auto simpson = resolve_quadrature(Quadrilateral, {QuadratureRule::Named{Kind::simpson}});
    compare_rules(simpson, QSimpson<2>());
    check_moments(simpson, 1, 0.5);
  }

  void
  check_iterated()
  {
    using namespace ReferenceCells;
    const auto iterate = [](const QuadratureRule &base, const unsigned int repeats) {
      return QuadratureRule{QuadratureRule::Iterated{
        std::make_shared<const QuadratureRule>(base), repeats}};
    };
    const QuadratureRule gauss{QuadratureRule::Named{Kind::gauss, 2}};
    compare_rules(resolve_quadrature(Quadrilateral, iterate(gauss, 3)),
                  QIterated<2>(QGauss<1>(2), 3));

    const QuadratureRule trapezoid{QuadratureRule::Named{Kind::trapezoid}};
    for (const auto repeats : {3u, 5u})
      {
        const auto rule = resolve_quadrature(Quadrilateral, iterate(trapezoid, repeats));
        compare_rules(rule, QIterated<2>(QTrapezoid<1>(), repeats));
        check_moments(rule, 1, 0.5);
      }

    // Right endpoint first, with unequal endpoint weights and a signed weight.
    const std::vector<Point<1>> points{Point<1>(1.0), Point<1>(0.4), Point<1>(0.0)};
    const std::vector<double> weights{1.25, -0.5, 0.25};
    const QuadratureRule custom{QuadratureRule::Explicit{1, {1, 0.4, 0}, weights}};
    const Quadrature<1> base(points, weights);
    compare_rules(resolve_quadrature(Line, iterate(custom, 2)), QIterated<1>(base, 2));
    compare_rules(resolve_quadrature(Quadrilateral, iterate(custom, 2)), QIterated<2>(base, 2));
  }
} // namespace

int
main()
{
  try
    {
      check_named();
      check_iterated();
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
