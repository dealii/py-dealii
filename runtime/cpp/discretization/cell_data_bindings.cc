#include "cell_data_bindings.h"
#include "cell_data.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/unique_ptr.h>

#include <algorithm>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    template <typename Number>
    using Array = nb::ndarray<nb::numpy, Number, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    template <typename Data, typename Number>
    std::unique_ptr<Data>
    from_array(std::shared_ptr<typename Data::Mesh> mesh, const Array<const Number> values,
               const std::size_t components)
    {
      dealii::Vector<Number> native_values;
      native_values.reinit(values.size(), true);
      if (values.size() != 0)
        std::copy_n(values.data(), values.size(), native_values.begin());
      return std::make_unique<Data>(std::move(mesh), std::move(native_values), components);
    }
  } // namespace

  template <int dim>
  void
  register_cell_data(nb::module_ &module)
  {
    using Data = CellDataHandle<dim>;
    using Mesh = typename Data::Mesh;
    nb::class_<Data>(module, "_CellData")
      .def(nb::new_([](std::shared_ptr<Mesh> mesh) {
        return std::make_unique<Data>(std::move(mesh));
      }), nb::arg("triangulation"))
      .def(nb::new_(&from_array<Data, double>), nb::arg("triangulation"),
           nb::arg("values").noconvert(), nb::arg("components") = 1)
      .def(nb::new_(&from_array<Data, float>), nb::arg("triangulation"),
           nb::arg("values").noconvert(), nb::arg("components") = 1)
      .def("__len__", &Data::size)
      .def("index", &Data::index, nb::arg("cell"))
      .def("get", &Data::get, nb::arg("index"))
      .def("set", &Data::set, nb::arg("index"), nb::arg("value"))
      .def_prop_ro("n_components", &Data::n_components)
      .def("copy_cell_to", [](const Data &data, const std::size_t index,
                             const Array<double> destination) {
        data.copy_cell_to(index, {destination.data(), destination.size()});
      }, nb::arg("index"), nb::arg("destination").noconvert())
      .def("set_cell", [](Data &data, const std::size_t index,
                          const Array<const double> source) {
        data.set_cell(index, {source.data(), source.size()});
      }, nb::arg("index"), nb::arg("source").noconvert())
      .def("validate_for", &Data::validate_for, nb::arg("triangulation"))
      .def("copy_to", [](const Data &data, const Array<double> destination) {
        data.copy_to({destination.data(), destination.size()});
      }, nb::arg("destination").noconvert());

    if constexpr (dim == 2)
      module.def("_mark_cells", [](Mesh &mesh, const Data &data, const bool fixed_fraction,
                                   const double refine, const double coarsen) {
        data.mark(mesh, fixed_fraction ? MarkingStrategy::fixed_fraction :
                                         MarkingStrategy::fixed_number, refine, coarsen);
      });
  }

  template void register_cell_data<2>(nb::module_ &);
  template void register_cell_data<3>(nb::module_ &);
} // namespace py_dealii
