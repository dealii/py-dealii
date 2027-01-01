#ifndef PY_DEALII_INDEX_SET_H
#define PY_DEALII_INDEX_SET_H

#include "native_types.h"

#include <deal.II/base/index_set.h>
#include <deal.II/dofs/dof_tools.h>

#include <nanobind/make_iterator.h>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

namespace py_dealii
{
  using DofIndex = dealii::IndexSet::size_type;

  inline void
  register_index_set(nanobind::module_ &module)
  {
    namespace nb = nanobind;
    using Set = dealii::IndexSet;

    nb::class_<Set>(module, "_IndexSet")
      .def_prop_ro("size", &Set::size)
      .def_prop_ro("cardinality", &Set::n_elements)
      .def("contains", [](const Set &indices, const DofIndex index) {
        return index < indices.size() && indices.is_element(index);
      })
      .def("nth_index_in_set", [](const Set &indices, const DofIndex position) {
        if (position >= indices.n_elements())
          throw nb::index_error("IndexSet position out of range");
        return indices.nth_index_in_set(position);
      })
      .def("__iter__", [](const Set &indices) {
        return nb::make_iterator(nb::type<Set>(), "IndexSetIterator",
                                 indices.begin(), indices.end());
      }, nb::keep_alive<0, 1>())
      .def("to_numpy", [](const Set &indices) {
        const auto count = static_cast<std::size_t>(indices.n_elements());
        auto values = std::make_unique<DofIndex[]>(count);
        std::copy(indices.begin(), indices.end(), values.get());
        nb::capsule owner(values.get(), [](void *data) noexcept {
          delete[] static_cast<DofIndex *>(data);
        });
        return nb::ndarray<nb::numpy, DofIndex, nb::ndim<1>, nb::c_contig>(
          values.release(), {count}, owner);
      });

    module.def("_make_index_set", [](const DofIndex size,
                                    const std::vector<DofIndex> &indices) {
      Set result(size);
      for (const auto index : indices)
        {
          if (index >= size)
            throw std::invalid_argument("IndexSet index is outside the ambient index space");
          result.add_index(index);
        }
      result.compress();
      return result;
    });
  }

  template <int dim, int spacedim>
  void
  register_boundary_dofs(nanobind::module_ &module)
  {
    namespace nb = nanobind;
    using BoundaryId = dealii::types::boundary_id;

    module.def("_extract_boundary_dofs",
               [](const DofLayoutHandle<dim, spacedim> &layout,
                  const std::optional<std::vector<BoundaryId>> &boundary_ids) {
                 const auto &dofs = layout.native();
                 if (boundary_ids && boundary_ids->empty())
                   return dealii::IndexSet(dofs.n_dofs());

                 std::set<BoundaryId> selected;
                 if (boundary_ids)
                   {
                     selected.insert(boundary_ids->begin(), boundary_ids->end());
                     if (selected.count(dealii::numbers::invalid_boundary_id) != 0)
                       throw std::invalid_argument("boundary ID is reserved by deal.II");
                   }
                 return dealii::DoFTools::extract_boundary_dofs<dim, spacedim>(
                   dofs, dealii::ComponentMask(), selected);
               },
               nb::arg("layout"), nb::arg("boundary_ids").none());
  }
} // namespace py_dealii

#endif
