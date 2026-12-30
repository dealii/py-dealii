#include "quadrature_rule.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <limits>
#include <optional>
#include <string>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using Points = nb::ndarray<nb::numpy, const double, nb::ndim<2>, nb::c_contig>;
    using Weights = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig>;

    QuadratureRule
    explicit_rule(const Points &points, const Weights &weights)
    {
      if (points.shape(1) > 3 || points.shape(0) == 0 || points.shape(0) != weights.size())
        throw std::invalid_argument("invalid explicit quadrature shape");
      if (weights.size() > std::numeric_limits<unsigned int>::max())
        throw std::overflow_error("explicit quadrature has too many points");
      std::vector<double> coordinates;
      if (points.size() != 0)
        coordinates.assign(points.data(), points.data() + points.size());
      return {QuadratureRule::Explicit{
        static_cast<unsigned int>(points.shape(1)), std::move(coordinates),
        {weights.data(), weights.data() + weights.size()}}};
    }

    template <int dim>
    nb::tuple
    snapshot(const dealii::Quadrature<dim> &rule)
    {
      std::vector<std::array<double, dim>> points(rule.size());
      for (unsigned int q = 0; q < rule.size(); ++q)
        for (int d = 0; d < dim; ++d)
          points[q][d] = rule.point(q)[d];
      return nb::make_tuple(points, rule.get_weights());
    }

    template <int dim = 0>
    nb::tuple
    quadrature_data(const QuadratureRule &rule, const std::string &name,
                    const std::optional<unsigned int> face)
    {
      for (const auto &cell : dealii::ReferenceCells::get_reference_cells_in_dim<dim>())
        if (cell.to_string() == name)
          {
            if (!face)
              return snapshot(resolve_quadrature(cell, rule));
            if constexpr (dim > 0)
              return snapshot(resolve_face_quadrature(cell, *face, rule));
            else
              throw std::invalid_argument("a vertex has no faces");
          }
      if constexpr (dim < 3)
        return quadrature_data<dim + 1>(rule, name, face);
      else
        throw std::invalid_argument("unknown integration reference cell " + name);
    }
  } // namespace

  void
  register_quadrature(nb::module_ &module)
  {
    using Kind = QuadratureRule::Kind;
    nb::enum_<Kind>(module, "_QuadratureKind")
      .value("QGauss", Kind::gauss)
      .value("QGaussLobatto", Kind::lobatto)
      .value("QMidpoint", Kind::midpoint)
      .value("QTrapezoid", Kind::trapezoid)
      .value("QSimpson", Kind::simpson);
    nb::class_<QuadratureRule>(module, "_QuadratureRule")
      .def_static("named", [](const Kind kind, const unsigned int n) {
        return QuadratureRule{QuadratureRule::Named{kind, n}};
      })
      .def_static("explicit_rule", &explicit_rule,
                  nb::arg("points").noconvert(), nb::arg("weights").noconvert())
      .def_static("iterated", [](const QuadratureRule &base, const unsigned int repeats) {
        return QuadratureRule{QuadratureRule::Iterated{
          std::make_shared<const QuadratureRule>(base), repeats}};
      });
    module.def("_quadrature_data", &quadrature_data<>, nb::arg("rule"),
               nb::arg("reference_cell"), nb::arg("face") = nb::none());
  }
} // namespace py_dealii
