#include "quadrature_rule.h"

#include <deal.II/base/quadrature_lib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <utility>

namespace py_dealii
{
  namespace
  {
    using namespace dealii;
    using Kind = QuadratureRule::Kind;

    constexpr auto max_points = std::numeric_limits<unsigned int>::max();

    unsigned int
    checked_size(const std::uint64_t size)
    {
      if (size > max_points)
        throw std::overflow_error("quadrature point count exceeds the native unsigned integer range");
      return static_cast<unsigned int>(size);
    }

    void
    check_tensor_size(const unsigned int line_size, const int dim)
    {
      unsigned int count = 1;
      for (int d = 0; d < dim; ++d)
        count = checked_size(std::uint64_t{count} * line_size);
    }

    unsigned int
    named_line_size(const QuadratureRule::Named &rule)
    {
      switch (rule.kind)
        {
          case Kind::midpoint: return 1;
          case Kind::trapezoid: return 2;
          case Kind::simpson: return 3;
          case Kind::gauss:
            if (rule.n == 0)
              throw std::invalid_argument("QGauss expects a positive order");
            // deal.II computes 2*n in its Jacobi root finder.
            if (rule.n > max_points / 2)
              throw std::overflow_error("QGauss order exceeds the native Jacobi root finder range");
            return rule.n;
          case Kind::lobatto:
            if (rule.n < 2)
              throw std::invalid_argument("QGaussLobatto expects at least two points");
            // deal.II forms (n-1) * Gamma(n) * Gamma(n+1) for the weights.
            if (2 * std::lgamma(static_cast<long double>(rule.n)) +
                  std::log(static_cast<long double>(rule.n) * (rule.n - 1)) >=
                std::log(std::numeric_limits<long double>::max()))
              throw std::overflow_error("QGaussLobatto order overflows native weight calculation");
            return rule.n;
        }
      throw std::invalid_argument("unknown named quadrature rule");
    }

    template <int dim>
    Quadrature<dim>
    resolve_named(const ReferenceCell<dim> &entity, const QuadratureRule::Named &rule)
    {
      const auto line_size = named_line_size(rule);
      // The Gauss-type cell rules with tabulated low orders have small fixed
      // sizes. For general orders the number of points is at most n^dim.
      check_tensor_size(line_size, dim);
      if (rule.kind == Kind::gauss)
        return entity.get_gauss_type_quadrature(rule.n);
      if (!entity.is_hyper_cube())
        throw std::invalid_argument("tensor-product quadrature is incompatible with " +
                                    entity.to_string());
      if constexpr (dim == 0)
        return QGauss<0>(1);
      else
        switch (rule.kind)
          {
            case Kind::midpoint: return QMidpoint<dim>();
            case Kind::trapezoid: return QTrapezoid<dim>();
            case Kind::simpson: return QSimpson<dim>();
            case Kind::lobatto: return QGaussLobatto<dim>(rule.n);
            case Kind::gauss: break;
          }
      throw std::invalid_argument("unknown named quadrature rule");
    }

    unsigned int
    explicit_size(const QuadratureRule::Explicit &rule, const unsigned int dim)
    {
      if (rule.integration_dimension != dim)
        throw std::invalid_argument("explicit quadrature requires integration dimension " +
                                    std::to_string(dim) + ", got " +
                                    std::to_string(rule.integration_dimension));
      const auto count = checked_size(rule.weights.size());
      if (count == 0 || rule.points.size() != std::uint64_t{count} * dim)
        throw std::invalid_argument("explicit quadrature requires matching nonempty points and weights");
      return count;
    }

    template <int dim>
    Quadrature<dim>
    resolve_explicit(const QuadratureRule::Explicit &rule)
    {
      const auto count = explicit_size(rule, dim);
      const auto finite = [](const double value) { return std::isfinite(value); };
      if (!std::all_of(rule.points.begin(), rule.points.end(), finite) ||
          !std::all_of(rule.weights.begin(), rule.weights.end(), finite))
        throw std::invalid_argument("explicit quadrature points and weights must be finite");
      std::vector<Point<dim>> points(count);
      auto coordinate = rule.points.begin();
      for (auto &point : points)
        for (int d = 0; d < dim; ++d)
          point[d] = *coordinate++;
      return Quadrature<dim>(std::move(points), std::vector<double>(rule.weights));
    }

    void
    check_repeats(const QuadratureRule::Iterated &rule)
    {
      if (!rule.base)
        throw std::invalid_argument("QIterated requires a base rule");
      if (rule.repeats == 0)
        throw std::invalid_argument("QIterated expects a positive number of copies");
      // deal.II allocates repeats+1 interval endpoints.
      checked_size(std::uint64_t{rule.repeats} + 1);
    }

    unsigned int
    iterated_size(const unsigned int base_size, const unsigned int repeats, const bool merge)
    {
      if (merge)
        return checked_size(std::uint64_t{base_size - 1} * repeats + 1);
      return checked_size(std::uint64_t{base_size} * repeats);
    }

    unsigned int
    minimum_line_size(const QuadratureRule &rule)
    {
      if (const auto *named = std::get_if<QuadratureRule::Named>(&rule.data))
        return named_line_size(*named);
      if (const auto *data = std::get_if<QuadratureRule::Explicit>(&rule.data))
        return explicit_size(*data, 1);
      const auto &iterated = std::get<QuadratureRule::Iterated>(rule.data);
      check_repeats(iterated);
      const unsigned int base_size = minimum_line_size(*iterated.base);
      // At most one point can merge at each shared endpoint.
      return std::max(iterated.repeats, iterated_size(base_size, iterated.repeats, true));
    }

    template <int dim>
    Quadrature<dim>
    resolve_iterated(const ReferenceCell<dim> &entity, const QuadratureRule::Iterated &rule)
    {
      if (dim == 0 || !entity.is_hyper_cube())
        throw std::invalid_argument("QIterated requires a positive-dimensional hypercube, got " +
                                    entity.to_string());
      check_repeats(rule);
      // Check for inevitable overflow before allocating the base rule. The
      // exact size depends on the endpoints of the resolved line rule.
      const unsigned int min_size = minimum_line_size(*rule.base);
      check_tensor_size(std::max(rule.repeats, iterated_size(min_size, rule.repeats, true)),
                        dim);
      const auto base = resolve_quadrature(ReferenceCells::Line, *rule.base);
      const auto &points = base.get_points();
      const auto left = std::count(points.begin(), points.end(), Point<1>(0.0));
      const auto right = std::count(points.begin(), points.end(), Point<1>(1.0));
      const bool merge = left != 0 && right != 0;
      if (merge && (left != 1 || right != 1))
        throw std::invalid_argument("QIterated base must have unique endpoints when it uses both");
      if (!std::all_of(points.begin(), points.end(), [](const auto &point) {
            return point[0] >= 0.0 && point[0] <= 1.0;
          }))
        throw std::invalid_argument("QIterated base points must lie on [0, 1]");
      const auto &weights = base.get_weights();
      const double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
      if (!(std::abs(sum - 1.0) < 1e-13))
        throw std::invalid_argument("QIterated base weights must sum to one");
      check_tensor_size(iterated_size(base.size(), rule.repeats, merge), dim);
      return QIterated<dim>(base, rule.repeats);
    }
  } // namespace

  template <int dim>
  dealii::Quadrature<dim>
  resolve_quadrature(const dealii::ReferenceCell<dim> &entity, const QuadratureRule &rule)
  {
    if (entity == dealii::ReferenceCells::Invalid<dim>)
      throw std::invalid_argument("quadrature requires a valid integration reference cell");
    if (const auto *named = std::get_if<QuadratureRule::Named>(&rule.data))
      return resolve_named(entity, *named);
    if (const auto *data = std::get_if<QuadratureRule::Explicit>(&rule.data))
      return resolve_explicit<dim>(*data);
    return resolve_iterated(entity, std::get<QuadratureRule::Iterated>(rule.data));
  }

  template dealii::Quadrature<0>
  resolve_quadrature(const dealii::ReferenceCell<0> &, const QuadratureRule &);
  template dealii::Quadrature<1>
  resolve_quadrature(const dealii::ReferenceCell<1> &, const QuadratureRule &);
  template dealii::Quadrature<2>
  resolve_quadrature(const dealii::ReferenceCell<2> &, const QuadratureRule &);
  template dealii::Quadrature<3>
  resolve_quadrature(const dealii::ReferenceCell<3> &, const QuadratureRule &);
} // namespace py_dealii
