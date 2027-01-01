#include "assembly/field_mapping.h"
#include "assembly/system_constraints.h"
#include "discretization/native_types.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/numerics/vector_tools_project.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <functional>
#include <stdexcept>
#include <vector>

namespace py_dealii
{
  namespace
  {
    namespace nb = nanobind;
    using Constraints = assembly::LayoutConstraints<DofLayout, 2, 2>;
    using Samples = nb::ndarray<nb::numpy, const double, nb::ndim<2>,
                                nb::c_contig, nb::device::cpu>;

    std::vector<double>
    project_q1_samples(const DofLayout &layout, const dealii::Mapping<2> &mapping,
                       const Constraints &constraints, const unsigned int order,
                       const Samples &samples)
    {
      constraints.validate_for(layout);
      assembly::validate_field_mapping(layout, mapping);
      const auto &dofs = layout.native();
      const auto *element = dynamic_cast<const dealii::FE_Q<2> *>(&dofs.get_fe());
      const auto *polynomial = dynamic_cast<const dealii::MappingQ<2> *>(&mapping);
      if (!element || element->degree != 1 || order < 2 ||
          (polynomial && polynomial->get_degree() != 1))
        throw std::invalid_argument("native sampled projection requires scalar Q1 and a degree-one mapping");
      const dealii::QGauss<2> quadrature(order);
      if (samples.shape(0) != dofs.get_triangulation().n_active_cells() ||
          samples.shape(1) != quadrature.size())
        throw std::invalid_argument("sample storage must match the active cells and Gauss rule");
      for (std::size_t i = 0; i < samples.size(); ++i)
        if (!std::isfinite(samples.data()[i]))
          throw std::invalid_argument("projection samples must be finite");

      dealii::Vector<double> result(dofs.n_dofs());
      using Cell = dealii::DoFHandler<2>::active_cell_iterator;
      const std::function<double(const Cell &, unsigned int)> source =
        [&](const Cell &cell, const unsigned int q) {
          return samples(cell->active_cell_index(), q);
        };
      dealii::VectorTools::project(mapping, dofs, constraints.constraints, quadrature, source,
                                   result);
      return {result.begin(), result.end()};
    }
  }

  void register_projection(nanobind::module_ &module)
  {
    using namespace nanobind::literals;
    module.def("_project_q1_samples", &project_q1_samples, "layout"_a, "mapping"_a,
               "constraints"_a, "order"_a, "samples"_a.noconvert());
  }
}
