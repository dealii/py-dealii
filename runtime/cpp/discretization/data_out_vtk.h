#ifndef PY_DEALII_DATA_OUT_VTK_H
#define PY_DEALII_DATA_OUT_VTK_H

#include <deal.II/numerics/data_out.h>

#include <nanobind/ndarray.h>
#include <nanobind/nanobind.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace py_dealii::detail
{
  namespace nb = nanobind;

  template <typename Number>
  nb::ndarray<nb::numpy, Number, nb::c_contig>
  own_vtk_array(std::unique_ptr<Number[]> values, std::initializer_list<std::size_t> shape)
  {
    nb::capsule owner(values.get(), [](void *data) noexcept {
      delete[] static_cast<Number *>(data);
    });
    return {values.release(), shape, owner};
  }

  template <int dim, int spacedim>
  class DataOutWithVtkArrays : public dealii::DataOut<dim, spacedim>
  {
  public:
    nb::tuple
    vtk_arrays() const
    {
      const auto &patches = this->get_patches();
      std::size_t n_points = 0;
      for (const auto &patch : patches)
        n_points += patch.data.n_cols();

      auto points = std::make_unique<float[]>(n_points * 3);
      auto cells = std::make_unique<std::int64_t[]>(n_points + patches.size());
      auto types = std::make_unique<std::uint8_t[]>(patches.size());
      std::size_t first_point = 0;
      std::size_t cell = 0;
      for (const auto &patch : patches)
        {
          const auto &reference_cell = patch.reference_cell;
          const auto n = patch.data.n_cols();
          const auto degree = patch.n_subdivisions;
          const bool higher_order = degree > 1;
          // build_patches requests curved_inner_cells, which stores the
          // coordinates of every higher-order sample in the patch.
          if (!patch.points_are_available && n != reference_cell.n_vertices())
            throw std::logic_error("DataOut patch is missing its mapped sample coordinates");
          types[cell] = higher_order ? reference_cell.vtk_lagrange_type() :
                                       reference_cell.vtk_linear_type();

          // As in the VTU writer, quadratic simplex samples already have VTK
          // order. Tensor-product patches store samples in lexicographic order.
          // Each patch has its own point IDs, including coincident points
          // carrying different values on opposite sides of a DG interface.
          const auto first_entry = first_point + cell;
          cells[first_entry] = n;
          std::array<unsigned int, dim> degrees;
          degrees.fill(degree);
          for (unsigned int sample = 0; sample < n; ++sample)
            {
              const auto vtk_point = 3 * (first_point + sample);
              for (unsigned int axis = 0; axis < spacedim; ++axis)
                points[vtk_point + axis] =
                  patch.points_are_available ?
                    patch.data(patch.data.n_rows() - spacedim + axis, sample) :
                    patch.vertices[sample][axis];
            }

          for (unsigned int node = 0; node < n; ++node)
            {
              unsigned int sample = node;
              unsigned int vtk_index = node;
              if (!higher_order)
                sample = reference_cell.vtk_vertex_to_deal_vertex(node);
              else if (reference_cell.is_hyper_cube())
                {
                  std::array<unsigned int, dim> lattice_indices;
                  unsigned int index = node;
                  for (auto &coordinate : lattice_indices)
                    {
                      coordinate = index % (degree + 1);
                      index /= degree + 1;
                    }
                  vtk_index = reference_cell.vtk_lexicographic_to_node_index(
                    lattice_indices, degrees, /* legacy_format = */ false);
                }
              cells[first_entry + 1 + vtk_index] = first_point + sample;
            }
          first_point += n;
          ++cell;
        }

      const auto names = this->get_dataset_names();
      const auto ranges = this->get_nonscalar_data_ranges();
      auto range = ranges.begin();
      nb::dict point_data;
      for (unsigned int row = 0; row < names.size();)
        {
          const bool grouped = range != ranges.end() && row == std::get<0>(*range);
          const bool is_tensor = grouped && std::get<3>(*range) ==
            dealii::DataComponentInterpretation::component_is_part_of_tensor;
          const unsigned int components = grouped ? std::get<1>(*range) + 1 - row : 1;
          const unsigned int width = is_tensor ? 9 : (grouped ? 3 : 1);
          if (is_tensor ? (components != 1 && components != 4 && components != 9) :
                          components > width)
            throw std::logic_error("DataOut point field has an unsupported component count");
          const auto &name = grouped ? std::get<2>(*range) : names[row];
          auto values = std::make_unique<float[]>(n_points * width);
          const unsigned int tensor_dim = components == 9 ? 3 : (components == 4 ? 2 : 1);
          std::size_t point = 0;
          for (const auto &patch : patches)
            for (unsigned int sample = 0; sample < patch.data.n_cols(); ++sample, ++point)
              for (unsigned int c = 0; c < components; ++c)
                {
                  // Match deal.II's writer by embedding the intrinsic tensor
                  // in the upper-left block of a row-major 3x3 tensor.
                  const auto index = is_tensor ? 3 * (c / tensor_dim) + c % tensor_dim : c;
                  values[point * width + index] = patch.data(row + c, sample);
                }

          point_data[nb::str(name.c_str())] =
            grouped ? own_vtk_array(std::move(values), {n_points, width}).cast() :
                      own_vtk_array(std::move(values), {n_points}).cast();
          row += components;
          if (grouped)
            ++range;
        }

      return nb::make_tuple(own_vtk_array(std::move(cells), {n_points + patches.size()}),
                            own_vtk_array(std::move(types), {patches.size()}),
                            own_vtk_array(std::move(points), {n_points, 3}),
                            point_data);
    }
  };
}

#endif
