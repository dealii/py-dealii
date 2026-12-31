#include "kelly_estimator.h"

#include "cell_data.h"
#include "native_types.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/fe/component_mask.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/error_estimator.h>

#include <nanobind/ndarray.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using Values = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    std::unique_ptr<CellData>
    estimate_kelly(const DofLayout &layout,
                   const dealii::Mapping<2> &mapping,
                   const unsigned int quadrature_points,
                   const Values values,
                   const std::uint64_t layout_generation,
                   const std::vector<bool> &components)
    {
      const auto &dofs = layout.native();
      if (layout.layout_generation() != layout_generation)
        throw std::invalid_argument("the DoF layout changed after the Kelly field snapshot");
      const auto &element = dofs.get_fe();
      const auto *system = dynamic_cast<const dealii::FESystem<2> *>(&element);
      const bool homogeneous_q = system != nullptr && system->n_base_elements() == 1 &&
                                 dynamic_cast<const dealii::FE_Q<2> *>(&system->base_element(0)) != nullptr;
      const bool scalar_q = dynamic_cast<const dealii::FE_Q<2> *>(&element) != nullptr;
      const bool simplex = dynamic_cast<const dealii::FE_SimplexP<2> *>(&element) != nullptr;
      const bool lower_degree = element.degree == 1 || element.degree == 2;
      if (!scalar_q && !(lower_degree && (simplex || homogeneous_q)))
        throw std::invalid_argument(
          "Kelly estimation requires scalar FE_Q, scalar P1/P2 or homogeneous vector Q1/Q2 elements");
      if (!components.empty() &&
          (components.size() != element.n_components() ||
           std::none_of(components.begin(), components.end(), [](const bool selected) { return selected; })))
        throw std::invalid_argument("the Kelly component mask must match the element and select a component");
      if (quadrature_points == 0)
        throw std::invalid_argument("Kelly quadrature needs a positive number of points");
      if (values.size() != dofs.n_dofs())
        throw std::invalid_argument("the Kelly field snapshot has the wrong size");
      const auto *const end = values.data() + values.size();
      if (!std::all_of(values.data(), end, [](const double value) { return std::isfinite(value); }))
        throw std::invalid_argument("the Kelly field snapshot must be finite");

      const auto &mesh = layout.triangulation();
      mesh->validate_mapping(mapping);
      const dealii::Vector<double> solution(values.data(), end);
      dealii::Vector<float> indicators(mesh->native().n_active_cells());
      dealii::KellyErrorEstimator<2>::estimate(
        mapping, dofs, dealii::QGauss<1>(quadrature_points), {}, solution, indicators,
        dealii::ComponentMask(components));
      return std::make_unique<CellData>(mesh, std::move(indicators));
    }
  } // namespace

  void
  register_kelly_estimator(nb::module_ &module)
  {
    // Keep the GIL while the estimator reads the live mesh and layout.
    module.def("_estimate_kelly", &estimate_kelly, nb::arg("layout"), nb::arg("mapping"),
               nb::arg("quadrature_points"), nb::arg("values").noconvert(),
               nb::arg("layout_generation"), nb::arg("components") = std::vector<bool>{});
  }
} // namespace py_dealii
