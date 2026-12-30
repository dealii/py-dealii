#include "dof_cell_bindings.h"
#include "dof_cells.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>

#include <memory>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using DofIndex = dealii::types::global_dof_index;
    using IndexArray = nb::ndarray<nb::numpy, DofIndex, nb::ndim<1>, nb::c_contig>;

    IndexArray
    indices_array(const DoFCell &cell)
    {
      auto storage = std::make_unique<std::vector<DofIndex>>(cell.dof_indices());
      const auto data = storage->data();
      const auto size = storage->size();
      const nb::capsule owner(storage.get(), [](void *ptr) noexcept {
        delete static_cast<std::vector<DofIndex> *>(ptr);
      });
      storage.release();
      return IndexArray(data, {size}, owner);
    }

    class DoFCellCursor
    {
    public:
      DoFCellCursor(std::shared_ptr<DofLayout> owner,
                    const std::uint64_t generation,
                    const bool active_only)
        : owner(std::move(owner))
        , generation(generation)
        , active_only(active_only)
        , cursor(begin(this->owner->native(), active_only))
      {}

      DoFCell next()
      {
        if (exhausted)
          throw nb::stop_iteration();
        check_dof_generation(*owner, generation);
        if (cursor == owner->native().end())
          {
            exhausted = true;
            throw nb::stop_iteration();
          }
        DoFCell cell(owner, cursor, generation);
        if (active_only)
          {
            NativeDoFHandler::active_cell_iterator active(cursor);
            cursor = ++active;
          }
        else
          ++cursor;
        return cell;
      }

    private:
      static NativeDoFHandler::cell_iterator
      begin(const NativeDoFHandler &handler, const bool active_only)
      {
        if (active_only)
          return handler.begin_active();
        return handler.begin();
      }

      std::shared_ptr<DofLayout> owner;
      std::uint64_t generation;
      bool active_only;
      NativeDoFHandler::cell_iterator cursor;
      bool exhausted = false;
    };

    class DoFCellRange
    {
    public:
      DoFCellRange(std::shared_ptr<DofLayout> owner, const bool active_only)
        : owner(std::move(owner))
        , generation(this->owner->layout_generation())
        , active_only(active_only)
      {
        this->owner->native();
      }

      DoFCellCursor iterate() const
      {
        check_dof_generation(*owner, generation);
        return DoFCellCursor(owner, generation, active_only);
      }

    private:
      std::shared_ptr<DofLayout> owner;
      std::uint64_t generation;
      bool active_only;
    };
  } // namespace

  void
  register_dof_cells(nb::module_ &module, nb::class_<DofLayout> &handler)
  {
    nb::class_<DoFCell, TriangulationCell>(module, "DoFCell")
      .def_prop_ro("dof_indices", &indices_array, nb::rv_policy::reference)
      .def("triangulation_cell", &DoFCell::triangulation_cell)
      .def("get_dof_values", [](const DoFCell &cell, const nb::object &u) -> nb::object {
        const auto function = nb::module_::import_("dealii.model.objects").attr("Function");
        if (!nb::isinstance(u, function))
          throw nb::type_error("Expected a dealii Function");
        return u.attr("_gather_dof_values")(nb::cast(cell.dof_handler()),
                                            nb::cast(indices_array(cell)));
      }, nb::arg("u"));

    nb::class_<DoFCellCursor>(module, "_DoFCellIterator")
      .def("__iter__", [](DoFCellCursor &self) -> DoFCellCursor & { return self; },
           nb::rv_policy::reference_internal)
      .def("__next__", &DoFCellCursor::next);

    nb::class_<DoFCellRange>(module, "_DoFCellRange")
      .def("__iter__", &DoFCellRange::iterate);

    handler
      .def("active_cells", [](std::shared_ptr<DofLayout> owner) {
        return DoFCellRange(std::move(owner), true);
      })
      .def("cells", [](std::shared_ptr<DofLayout> owner) {
        return DoFCellRange(std::move(owner), false);
      });
  }
} // namespace py_dealii
