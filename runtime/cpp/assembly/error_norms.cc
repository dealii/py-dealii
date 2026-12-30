#include "error_norms.h"

#include "discretization/cell_data.h"
#include "discretization/native_types.h"
#include "discretization/quadrature_rule.h"

#include <deal.II/base/function.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/numerics/vector_tools_integrate_difference.h>

#include <nanobind/ndarray.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace py_dealii::assembly
{
  namespace
  {
    using namespace dealii;
    using Snapshot = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using Batch = nb::ndarray<nb::numpy, const double, nb::c_contig, nb::device::cpu>;

    VectorTools::NormType
    checked_norm(const std::string_view name)
    {
      if (name == "L2_norm")
        return VectorTools::L2_norm;
      if (name == "H1_norm")
        return VectorTools::H1_norm;
      if (name == "H1_seminorm")
        return VectorTools::H1_seminorm;
      if (name == "Linfty_norm")
        return VectorTools::Linfty_norm;
      throw std::invalid_argument("unsupported VectorTools error norm");
    }

    void
    validate_layout(const DofLayout &layout,
                    const std::uint64_t mesh_generation,
                    const std::uint64_t layout_generation)
    {
      if (layout.triangulation()->generation() != mesh_generation)
        throw std::invalid_argument("the triangulation changed during error integration");
      if (layout.layout_generation() != layout_generation)
        throw std::invalid_argument("the DoF layout changed during error integration");
    }

    class ExactSolution final : public Function<2>
    {
    public:
      ExactSolution(nb::callable evaluate,
                    const DofLayout &layout,
                    const std::uint64_t mesh_generation,
                    const std::uint64_t layout_generation)
        : evaluate(std::move(evaluate))
        , layout(layout)
        , mesh_generation(mesh_generation)
        , layout_generation(layout_generation)
      {}

      void
      value_list(const std::vector<Point<2>> &points,
                 std::vector<double> &values,
                 const unsigned int component) const override
      {
        const auto batch = evaluate_on(points, "value", component, {points.size()});
        std::copy_n(batch.data(), values.size(), values.begin());
      }

      void
      gradient_list(const std::vector<Point<2>> &points,
                    std::vector<Tensor<1, 2>> &gradients,
                    const unsigned int component) const override
      {
        const auto batch = evaluate_on(points, "gradient", component, {points.size(), 2});
        for (std::size_t q = 0; q < gradients.size(); ++q)
          for (unsigned int d = 0; d < 2; ++d)
            gradients[q][d] = batch.data()[2 * q + d];
      }

    private:
      Batch
      evaluate_on(const std::vector<Point<2>> &points,
                  const char *operation,
                  const unsigned int component,
                  const std::initializer_list<std::size_t> shape) const
      {
        if (component != 0)
          throw std::invalid_argument("error integration expects scalar callback data");

        auto coordinates = std::make_unique<double[]>(points.size() * 2);
        for (std::size_t q = 0; q < points.size(); ++q)
          for (unsigned int d = 0; d < 2; ++d)
            coordinates[2 * q + d] = points[q][d];
        const nb::capsule owner(coordinates.get(), [](void *ptr) noexcept {
          delete[] static_cast<double *>(ptr);
        });
        const Batch input(coordinates.release(), {points.size(), 2}, owner);
        const nb::object result = evaluate(input, operation);

        // A callback can reenter Python and invalidate active iterators.
        // Check before returning control to the native cell loop.
        validate_layout(layout, mesh_generation, layout_generation);
        Batch batch;
        if (!nb::try_cast(result, batch, false) || batch.ndim() != shape.size() ||
            !std::equal(shape.begin(), shape.end(), batch.shape_ptr()))
          throw std::invalid_argument("the exact solution returned an invalid callback array");
        if (!std::all_of(batch.data(), batch.data() + batch.size(),
                         [](const double value) { return std::isfinite(value); }))
          throw std::invalid_argument("the exact solution callback data must be finite");
        return batch;
      }

      nb::callable evaluate;
      const DofLayout &layout;
      const std::uint64_t mesh_generation;
      const std::uint64_t layout_generation;
    };

    void
    validate_cell_norms(const Vector<double> &values)
    {
      if (!std::all_of(values.begin(), values.end(), [](const double value) {
            return std::isfinite(value) && value >= 0.0;
          }))
        throw std::invalid_argument("cellwise error norms must be finite and nonnegative");
    }

    std::unique_ptr<CellData>
    integrate_difference(const DofLayout &layout,
                         const Mapping<2> &mapping,
                         const QuadratureRule &rule,
                         const std::string_view norm_name,
                         const Snapshot values,
                         const std::uint64_t mesh_generation,
                         const std::uint64_t layout_generation,
                         const nb::callable &evaluate)
    {
      const auto norm = checked_norm(norm_name);
      validate_layout(layout, mesh_generation, layout_generation);
      const auto &dofs = layout.native();
      const auto &element = dofs.get_fe();
      if (dynamic_cast<const FE_Q<2> *>(&element) == nullptr ||
          (element.degree != 1 && element.degree != 2))
        throw std::invalid_argument("error integration requires a scalar Q1 or Q2 element");
      if (values.size() != dofs.n_dofs())
        throw std::invalid_argument("the error integration field snapshot has the wrong size");
      const auto *const end = values.data() + values.size();
      if (!std::all_of(values.data(), end, [](const double value) { return std::isfinite(value); }))
        throw std::invalid_argument("the error integration field snapshot must be finite");

      const auto mesh = layout.triangulation();
      mesh->validate_mapping(mapping);
      const auto reference_cell = mesh->native_reference_cell();
      const auto quadrature = resolve_quadrature(reference_cell, rule);
      for (const auto &point : quadrature.get_points())
        if (!reference_cell.contains_point(point))
          throw std::invalid_argument("error quadrature points must lie in the reference cell");
      const Vector<double> solution(values.data(), end);
      const ExactSolution exact(evaluate, layout, mesh_generation, layout_generation);
      Vector<double> errors;
      VectorTools::integrate_difference(mapping, dofs, solution, exact, errors, quadrature, norm);
      validate_cell_norms(errors);
      return std::make_unique<CellData>(mesh, std::move(errors));
    }

    double
    compute_global_error(const Mesh &mesh, const CellData &errors, const std::string_view norm_name)
    {
      const auto norm = checked_norm(norm_name);
      errors.validate_for(mesh);
      Vector<double> values(errors.size());
      errors.copy_to(ArrayView<double>(values.begin(), values.size()));
      validate_cell_norms(values);
      return VectorTools::compute_global_error(mesh.native(), values, norm);
    }
  } // namespace

  void
  register_error_norms(nb::module_ &module)
  {
    // Keep the GIL while deal.II reads the live mesh and calls the exact solution.
    module.def("_integrate_difference", &integrate_difference, nb::arg("layout"), nb::arg("mapping"),
               nb::arg("quadrature"), nb::arg("norm"), nb::arg("values").noconvert(),
               nb::arg("mesh_generation"), nb::arg("layout_generation"), nb::arg("evaluate"));
    module.def("_compute_global_error", &compute_global_error,
               nb::arg("triangulation"), nb::arg("errors"), nb::arg("norm"));
  }
} // namespace py_dealii::assembly
