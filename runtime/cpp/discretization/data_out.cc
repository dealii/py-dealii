#include "cell_data.h"
#include "data_out.h"
#include "data_out_cell_data.h"
#include "data_out_expression.h"
#include "data_out_vtk.h"
#include "native_types.h"

#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_out.h>

#include <nanobind/ndarray.h>
#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <deque>
#include <filesystem>
#include <fstream>
#include <limits>
#include <locale>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using data_out::ExpressionData;
    using data_out::Values;
    using Fields = std::vector<std::pair<std::string, std::variant<Values, ExpressionData>>>;

    class PvdTimePrecision : public std::num_put<char>
    {
      iter_type
      do_put(iter_type out, std::ios_base &stream, const char fill, const double value) const override
      {
        // The native PVD writer selects 12 significant digits. Preserve each
        // time as a round-trippable double even when adjacent times are close.
        const auto precision = stream.precision(std::numeric_limits<double>::max_digits10);
        out = std::num_put<char>::do_put(out, stream, fill, value);
        stream.precision(precision);
        return out;
      }
    };

    void
    write_pvd_record(const std::filesystem::path &path,
                     const std::vector<std::pair<double, std::string>> &frames)
    {
      std::ofstream stream;
      stream.exceptions(std::ios::badbit | std::ios::failbit);
      stream.imbue(std::locale(std::locale::classic(), new PvdTimePrecision));
      stream.open(path, std::ios::binary);
      dealii::DataOutBase::write_pvd_record(stream, frames);
      stream.close();
    }

    template <int dim, int spacedim>
    class DataOutPatches
    {
    public:
      using Layout = DofLayoutHandle<dim, spacedim>;
      using Mapping = dealii::Mapping<dim, spacedim>;
      using Postprocessor = data_out::ExpressionPostprocessor<dim, spacedim>;

      DataOutPatches(const DataOutPatches &) = delete;
      DataOutPatches &operator=(const DataOutPatches &) = delete;

      DataOutPatches(std::shared_ptr<Layout> layout,
                     std::shared_ptr<const Mapping> mapping,
                     const Fields &fields,
                     unsigned int subdivisions,
                     const bool mask_invalid)
        : layout(std::move(layout))
        , mapping(std::move(mapping))
      {
        const auto &handler = this->layout->native();
        const auto &mesh = *this->layout->triangulation();
        const auto cell = mesh.native_reference_cell();
        if (!(cell.is_hyper_cube() || (dim == 2 && cell.is_simplex())))
          throw std::invalid_argument("DataOut needs a tensor-product cell or a triangle");
        const auto *tensor_mapping =
          dynamic_cast<const dealii::MappingQ<dim, spacedim> *>(this->mapping.get());
        const unsigned int mapping_degree = tensor_mapping ? tensor_mapping->get_degree() : 1;
        if (mapping_degree > 1)
          mesh.validate_mapping_compatibility(*this->mapping);
        else
          mesh.validate_mapping(*this->mapping);

        const auto &element = handler.get_fe();
        bool simplex_dg = false;
        if constexpr (dim == 2 && spacedim == 2)
          simplex_dg =
            dynamic_cast<const dealii::FE_SimplexDGP<dim, spacedim> *>(&element) != nullptr;

        if ((element.degree == 0 && !simplex_dg &&
             dynamic_cast<const dealii::FE_DGQ<dim, spacedim> *>(&element) == nullptr) ||
            (cell.is_simplex() && element.degree > 2))
          throw std::invalid_argument(
            "DataOut needs a positive field degree, scalar FE_DGQ(0), or a supported triangle degree up to 2");
        // Even a constant field needs the vertices of each output cell.
        const unsigned int field_subdivisions = std::max(1u, element.degree);
        if (subdivisions == 0)
          subdivisions = std::max(field_subdivisions, mapping_degree);
        if ((mapping_degree == 1 && subdivisions != field_subdivisions) ||
            subdivisions < field_subdivisions)
          throw std::invalid_argument(
            "DataOut needs n_subdivisions=" + std::to_string(field_subdivisions) +
            " to preserve the field order with one VTU cell per active cell");
        if (fields.empty())
          throw std::invalid_argument("DataOut needs at least one Function or pointwise UFL expression");

        output.attach_dof_handler(handler);
        for (const auto &[name, field] : fields)
          if (const auto *values = std::get_if<Values>(&field))
            add_function(name, *values, handler.n_dofs(), element.n_components());
          else
            {
              postprocessors.push_back(std::make_unique<Postprocessor>(
                name, std::get<ExpressionData>(field), handler, *this->mapping, subdivisions,
                mask_invalid));
              const auto &postprocessor = *postprocessors.back();
              output.add_data_vector(postprocessor.primary_vector(), postprocessor);
            }

        // Keep the native patches and their active-cell traversal order for
        // consumers that also need the mapped points and field associations.
        dealii::DataOutBase::VtkFlags flags;
        flags.write_higher_order_cells = subdivisions > 1;
        flags.print_date_and_time = false;
        output.set_flags(flags);
        output.build_patches(*this->mapping, subdivisions, output.curved_inner_cells);
        for (const auto &postprocessor : postprocessors)
          postprocessor->rethrow_failure();
        for (const auto &postprocessor : postprocessors)
          postprocessor->raise_invalid_sample();
      }

      void
      write_vtu(const std::filesystem::path &path) const
      {
        std::ofstream stream;
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        stream.imbue(std::locale::classic());
        stream.precision(std::numeric_limits<float>::max_digits10);
        stream.open(path, std::ios::binary);
        output.write_vtu(stream);
        stream.close();
        detail::append_vtu_cell_data(path, cell_values);
      }

      void
      set_cell_fields(const std::vector<std::pair<std::string, const CellDataHandle<dim> *>> &fields)
      {
        const auto &mesh = *layout->triangulation();
        const auto &tria = mesh.native();
        const auto [first_cell, next_cell] = output.get_cell_selection();
        // deal.II builds patches in the order of its cell selection. Walk
        // that same selection to map each output cell to its active-cell ID.
        std::vector<unsigned int> active_indices;
        active_indices.reserve(tria.n_active_cells());
        for (auto cell = first_cell(tria); cell != tria.end(); cell = next_cell(tria, cell))
          active_indices.push_back(cell->active_cell_index());
        if (active_indices.size() != output.get_patches().size() ||
            active_indices.size() != tria.n_active_cells())
          throw std::logic_error("DataOut needs one patch per active cell for CellData");

        detail::VtkCellData ordered;
        ordered.reserve(fields.size());
        std::vector<double> snapshot(tria.n_active_cells());
        for (const auto &[name, field] : fields)
          {
            if (field == nullptr)
              throw std::invalid_argument("DataOut needs a CellData field");
            field->validate_for(mesh);
            field->copy_to(dealii::make_array_view(snapshot));
            auto &values = ordered.emplace_back(name, std::vector<double>{}).second;
            values.reserve(active_indices.size());
            for (const auto index : active_indices)
              values.push_back(snapshot[index]);
          }
        cell_values = std::move(ordered);
      }

      nb::dict
      cell_arrays() const
      {
        nb::dict arrays;
        for (const auto &[name, values] : cell_values)
          {
            auto copy = std::make_unique<double[]>(values.size());
            std::copy(values.begin(), values.end(), copy.get());
            arrays[nb::str(name.c_str())] =
              detail::own_vtk_array(std::move(copy), {values.size()}).cast();
          }
        return arrays;
      }

      nb::tuple
      vtk_arrays() const
      {
        return output.vtk_arrays();
      }

    private:
      void
      add_function(const std::string &name,
                   const Values &values,
                   const dealii::types::global_dof_index n_dofs,
                   const unsigned int components)
      {
        namespace interpretation = dealii::DataComponentInterpretation;
        if (values.shape(0) != n_dofs)
          throw std::invalid_argument("DataOut Function values do not match the DoF layout");
        if (components < 1 || components > spacedim)
          throw std::invalid_argument("DataOut needs one to spacedim Function components");

        auto &snapshot = function_values.emplace_back(n_dofs);
        std::copy_n(values.data(), n_dofs, snapshot.begin());
        const bool spatial_vector = components > 1 && components == spacedim;
        const auto kind = spatial_vector ? interpretation::component_is_part_of_vector :
                                           interpretation::component_is_scalar;
        auto names = std::vector<std::string>(components, name);
        // deal.II groups exactly spacedim components into a VTK vector.
        if (components > 1 && !spatial_vector)
          for (unsigned int component = 0; component < components; ++component)
            names[component] += "_" + std::to_string(component);
        output.add_data_vector(snapshot,
                               names,
                               output.type_dof_data,
                               std::vector(components, kind));
      }

      // The writer holds references into these members until it is destroyed.
      std::shared_ptr<Layout> layout;
      std::shared_ptr<const Mapping> mapping;
      std::deque<dealii::Vector<double>> function_values;
      std::vector<std::unique_ptr<Postprocessor>> postprocessors;
      detail::DataOutWithVtkArrays<dim, spacedim> output;
      detail::VtkCellData cell_values;
    };
  }

  template <int dim, int spacedim>
  void
  register_data_out(nb::module_ &module)
  {
    if constexpr (dim == spacedim || dim == 2)
      {
        using Patches = DataOutPatches<dim, spacedim>;
        auto patches = nb::class_<Patches>(module, "_DataOutPatches")
          .def("write_vtu", &Patches::write_vtu, nb::arg("path"))
          .def("vtk_arrays", &Patches::vtk_arrays)
          .def("cell_arrays", &Patches::cell_arrays);
        if constexpr (dim == spacedim && (dim == 2 || dim == 3))
          patches.def("_set_cell_fields", &Patches::set_cell_fields, nb::arg("fields"));
        module.def("_build_data_out_patches",
                   [](std::shared_ptr<typename Patches::Layout> layout,
                      std::shared_ptr<const typename Patches::Mapping> mapping,
                      const Fields &fields,
                      const unsigned int subdivisions,
                      const bool mask_invalid) {
                     return std::make_unique<Patches>(
                       std::move(layout), std::move(mapping), fields, subdivisions, mask_invalid);
                   },
                   nb::arg("handler"), nb::arg("mapping"), nb::arg("fields"), nb::arg("subdivisions"),
                   nb::arg("mask_invalid") = false);
        module.def("_write_pvd_record", &write_pvd_record, nb::arg("path"), nb::arg("frames"));
      }
  }

#define PY_DEALII_PAIR(dim, spacedim) \
  template void register_data_out<dim, spacedim>(nb::module_ &);
#include "native_pairs.inc"
#undef PY_DEALII_PAIR
}
