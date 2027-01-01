#include "error_norms.h"
#include "field_mapping.h"

#include "discretization/cell_data.h"
#include "discretization/mapping_q_cache.h"
#include "discretization/native_types.h"
#include "discretization/quadrature_rule.h"

#include <deal.II/base/function.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/numerics/vector_tools_integrate_difference.h>

#include <nanobind/ndarray.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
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
    using Norm = VectorTools::NormType;

    Norm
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
                    const Mapping<2> &mapping,
                    const std::uint64_t mesh_generation,
                    const std::uint64_t layout_generation)
        : evaluate(std::move(evaluate))
        , layout(layout)
        , mesh_generation(mesh_generation)
        , layout_generation(layout_generation)
        , geometry_generation(layout.triangulation()->geometry_generation())
        , cache(dynamic_cast<const CheckedMappingQCache *>(&mapping))
        , cache_revision(cache ? cache->checked_revision(*layout.triangulation()) : 0)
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
        if (layout.triangulation()->geometry_generation() != geometry_generation)
          throw std::invalid_argument("the triangulation geometry changed during error integration");
        if (cache && cache->checked_revision(*layout.triangulation()) != cache_revision)
          throw std::invalid_argument("the mapping cache changed during error integration");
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
      const std::uint64_t geometry_generation;
      const CheckedMappingQCache *cache;
      const std::uint64_t cache_revision;
    };

    void
    validate_cell_norm(const double value)
    {
      if (!std::isfinite(value) || value < 0.0)
        throw std::invalid_argument("cellwise error norms must be finite and nonnegative");
    }

    const double *
    validate_error_inputs(const DofLayout &layout,
                          const Mapping<2> &mapping,
                          const Snapshot &values,
                          const std::uint64_t mesh_generation,
                          const std::uint64_t layout_generation)
    {
      validate_layout(layout, mesh_generation, layout_generation);
      const auto &dofs = layout.native();
      const auto &element = dofs.get_fe();
      if (dynamic_cast<const FE_Q<2> *>(&element) == nullptr)
        throw std::invalid_argument("error integration requires a scalar FE_Q element");
      if (values.size() != dofs.n_dofs())
        throw std::invalid_argument("the error integration field snapshot has the wrong size");
      const auto *const end = values.data() + values.size();
      if (!std::all_of(values.data(), end, [](const double value) { return std::isfinite(value); }))
        throw std::invalid_argument("the error integration field snapshot must be finite");
      validate_field_mapping(layout, mapping);
      return end;
    }

    Quadrature<2>
    error_quadrature(const ReferenceCell<2> &reference_cell, const QuadratureRule &rule)
    {
      const auto quadrature = resolve_quadrature(reference_cell, rule);
      for (const auto &point : quadrature.get_points())
        if (!reference_cell.contains_point(point))
          throw std::invalid_argument("error quadrature points must lie in the reference cell");
      return quadrature;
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
      const auto *const end = validate_error_inputs(layout, mapping, values,
                                                    mesh_generation, layout_generation);
      const auto mesh = layout.triangulation();
      const auto quadrature = error_quadrature(mesh->native_reference_cell(), rule);
      const Vector<double> solution(values.data(), end);
      const ExactSolution exact(evaluate, layout, mapping, mesh_generation, layout_generation);
      Vector<double> errors;
      VectorTools::integrate_difference(mapping, layout.native(), solution, exact, errors,
                                        quadrature, norm);
      for (const double value : errors)
        validate_cell_norm(value);
      return std::make_unique<CellData>(mesh, std::move(errors));
    }

    struct RequestedNorm
    {
      Norm norm;
      std::size_t index;
    };

    // One workspace per resolved rule, reused on each active cell.
    class ErrorGroup
    {
    public:
      ErrorGroup(const Mapping<2> &mapping,
                 const FiniteElement<2> &element,
                 const Quadrature<2> &quadrature,
                 std::vector<RequestedNorm> requests)
        : requests(std::move(requests))
        , integrate_values(wants(VectorTools::L2_norm) || wants(VectorTools::H1_norm))
        , full_h1(wants(VectorTools::H1_norm))
        , seminorm(wants(VectorTools::H1_seminorm))
        , sample_max(wants(VectorTools::Linfty_norm))
        , fe_values(mapping, element, quadrature, update_flags())
        , discrete_values((integrate_values || sample_max) ? quadrature.size() : 0)
        , exact_values(discrete_values.size())
        , discrete_gradients((full_h1 || seminorm) ? quadrature.size() : 0)
        , exact_gradients(discrete_gradients.size())
      {}

      void
      accumulate(const DoFHandler<2>::active_cell_iterator &cell,
                 const Vector<double> &solution,
                 const ExactSolution &exact,
                 std::vector<double> &totals)
      {
        fe_values.reinit(cell);
        const auto &points = fe_values.get_quadrature_points();
        double value_squared = 0.0;
        double maximum = 0.0;
        if (integrate_values || sample_max)
          {
            fe_values.get_function_values(solution, discrete_values);
            exact.value_list(points, exact_values, 0);
            for (const auto q : fe_values.quadrature_point_indices())
              {
                const double difference = exact_values[q] - discrete_values[q];
                if (integrate_values)
                  value_squared += difference * difference * fe_values.JxW(q);
                if (sample_max)
                  {
                    validate_cell_norm(std::abs(difference));
                    maximum = std::max(maximum, std::abs(difference));
                  }
              }
          }

        // Start full H1 with the value integral, as integrate_difference does.
        // Signed custom weights can make a component negative while H1 is real.
        double h1_squared = value_squared;
        double gradient_squared = 0.0;
        if (full_h1 || seminorm)
          {
            fe_values.get_function_gradients(solution, discrete_gradients);
            exact.gradient_list(points, exact_gradients, 0);
            for (const auto q : fe_values.quadrature_point_indices())
              {
                const double weighted = (exact_gradients[q] - discrete_gradients[q]).norm_square() *
                                        fe_values.JxW(q);
                if (full_h1)
                  h1_squared += weighted;
                if (seminorm)
                  gradient_squared += weighted;
              }
          }

        for (const auto &[norm, index] : requests)
          switch (norm)
            {
              case VectorTools::L2_norm: add_integral(value_squared, totals[index]); break;
              case VectorTools::H1_norm: add_integral(h1_squared, totals[index]); break;
              case VectorTools::H1_seminorm: add_integral(gradient_squared, totals[index]); break;
              case VectorTools::Linfty_norm: totals[index] = std::max(totals[index], maximum); break;
              default: throw std::logic_error("unexpected error norm");
            }
      }

    private:
      bool
      wants(const Norm norm) const
      {
        return std::any_of(requests.begin(), requests.end(), [norm](const auto &request) {
          return request.norm == norm;
        });
      }

      UpdateFlags
      update_flags() const
      {
        auto flags = update_quadrature_points;
        if (integrate_values || sample_max)
          flags |= update_values;
        if (full_h1 || seminorm)
          flags |= update_gradients;
        if (integrate_values || full_h1 || seminorm)
          flags |= update_JxW_values;
        return flags;
      }

      static void
      add_integral(const double squared, double &total)
      {
        const double cell_norm = std::sqrt(squared);
        validate_cell_norm(cell_norm);
        total += cell_norm * cell_norm;
      }

      std::vector<RequestedNorm> requests;
      const bool integrate_values;
      const bool full_h1;
      const bool seminorm;
      const bool sample_max;
      FEValues<2> fe_values;
      std::vector<double> discrete_values, exact_values;
      std::vector<Tensor<1, 2>> discrete_gradients, exact_gradients;
    };

    std::vector<double>
    error_norms(const DofLayout &layout,
                const Mapping<2> &mapping,
                const QuadratureRule *rule,
                const std::vector<std::string> &norm_names,
                const Snapshot values,
                const std::uint64_t mesh_generation,
                const std::uint64_t layout_generation,
                const nb::callable &evaluate)
    {
      if (norm_names.empty())
        throw std::invalid_argument("at least one error norm is required");
      std::vector<Norm> norms;
      std::vector<RequestedNorm> integral_requests, sampling_requests;
      for (const auto &name : norm_names)
        {
          const auto norm = checked_norm(name);
          if (std::find(norms.begin(), norms.end(), norm) != norms.end())
            throw std::invalid_argument("repeated error norm");
          auto &requests = !rule && norm == VectorTools::Linfty_norm ?
                             sampling_requests : integral_requests;
          requests.push_back({norm, norms.size()});
          norms.push_back(norm);
        }

      const auto *const end = validate_error_inputs(layout, mapping, values,
                                                    mesh_generation, layout_generation);
      const auto &dofs = layout.native();
      const auto &element = dofs.get_fe();
      const auto reference_cell = layout.triangulation()->native_reference_cell();
      std::vector<std::unique_ptr<ErrorGroup>> groups;
      if (rule)
        groups.push_back(std::make_unique<ErrorGroup>(
          mapping, element, error_quadrature(reference_cell, *rule), std::move(integral_requests)));
      else
        {
          if (!reference_cell.is_hyper_cube())
            throw std::invalid_argument("default error quadrature requires a quadrilateral");
          if (!integral_requests.empty())
            groups.push_back(std::make_unique<ErrorGroup>(
              mapping, element, QGauss<2>(element.degree + 1), std::move(integral_requests)));
          if (!sampling_requests.empty())
            groups.push_back(std::make_unique<ErrorGroup>(
              mapping, element, QIterated<2>(QTrapezoid<1>(), 2 * element.degree + 1),
              std::move(sampling_requests)));
        }

      const Vector<double> solution(values.data(), end);
      const ExactSolution exact(evaluate, layout, mapping, mesh_generation, layout_generation);
      std::vector<double> totals(norms.size());
      for (const auto &cell : dofs.active_cell_iterators())
        if (cell->is_locally_owned())
          for (auto &group : groups)
            group->accumulate(cell, solution, exact, totals);

      for (std::size_t i = 0; i < norms.size(); ++i)
        if (norms[i] != VectorTools::Linfty_norm)
          totals[i] = std::sqrt(totals[i]);
      return totals;
    }

    double
    compute_global_error(const Mesh &mesh, const CellData &errors, const std::string_view norm_name)
    {
      const auto norm = checked_norm(norm_name);
      errors.validate_for(mesh);
      Vector<double> values(errors.size());
      errors.copy_to(ArrayView<double>(values.begin(), values.size()));
      for (const double value : values)
        validate_cell_norm(value);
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
    module.def("_error_norms", &error_norms, nb::arg("layout"), nb::arg("mapping"),
               nb::arg("quadrature").none(), nb::arg("norms"), nb::arg("values").noconvert(),
               nb::arg("mesh_generation"), nb::arg("layout_generation"), nb::arg("evaluate"));
    module.def("_compute_global_error", &compute_global_error,
               nb::arg("triangulation"), nb::arg("errors"), nb::arg("norm"));
  }
} // namespace py_dealii::assembly
