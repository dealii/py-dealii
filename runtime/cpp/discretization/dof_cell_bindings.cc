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

    template <class Cell>
    IndexArray
    indices_array(const Cell &cell)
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

    template <int dim>
    class DoFCellCursor
    {
      using Layout = DofLayoutHandle<dim, dim>;
      using Handler = dealii::DoFHandler<dim>;
      using Cell = DoFCellHandle<dim>;

    public:
      DoFCellCursor(std::shared_ptr<Layout> owner,
                    const std::uint64_t generation,
                    const bool active_only)
        : owner(std::move(owner))
        , generation(generation)
        , active_only(active_only)
        , cursor(begin(this->owner->native(), active_only))
      {}

      Cell next()
      {
        if (exhausted)
          throw nb::stop_iteration();
        check_dof_generation(*owner, generation);
        if (cursor == owner->native().end())
          {
            exhausted = true;
            throw nb::stop_iteration();
          }
        Cell cell(owner, cursor, generation);
        if (active_only)
          {
            typename Handler::active_cell_iterator active(cursor);
            cursor = ++active;
          }
        else
          ++cursor;
        return cell;
      }

    private:
      static typename Handler::cell_iterator
      begin(const Handler &handler, const bool active_only)
      {
        if (active_only)
          return handler.begin_active();
        return handler.begin();
      }

      std::shared_ptr<Layout> owner;
      std::uint64_t generation;
      bool active_only;
      typename Handler::cell_iterator cursor;
      bool exhausted = false;
    };

    class LevelCellCursor
    {
    public:
      LevelCellCursor(std::shared_ptr<DoFLevelCell::Layout> owner, unsigned int level,
                      std::uint64_t generation)
        : owner(std::move(owner))
        , generation(generation)
        , cursor(this->owner->native().begin_mg(level))
        , end(this->owner->native().end_mg(level))
      {}

      DoFLevelCell next()
      {
        if (exhausted)
          throw nb::stop_iteration();
        if (owner->mg_generation() != generation)
          throw std::invalid_argument("the level traversal is stale after multigrid redistribution");
        if (cursor == end)
          {
            exhausted = true;
            throw nb::stop_iteration();
          }
        return DoFLevelCell(owner, cursor++, generation);
      }

    private:
      std::shared_ptr<DoFLevelCell::Layout> owner;
      std::uint64_t generation;
      DoFLevelCell::Iterator cursor;
      DoFLevelCell::Iterator end;
      bool exhausted = false;
    };

    class LevelCellRange
    {
    public:
      LevelCellRange(std::shared_ptr<DoFLevelCell::Layout> owner, std::int64_t level)
        : owner(std::move(owner))
        , level(this->owner->checked_mg_level(level))
        , generation(this->owner->mg_generation())
      {}

      LevelCellCursor iterate() const
      {
        if (owner->mg_generation() != generation)
          throw std::invalid_argument("the level traversal is stale after multigrid redistribution");
        return LevelCellCursor(owner, level, generation);
      }

    private:
      std::shared_ptr<DoFLevelCell::Layout> owner;
      unsigned int level;
      std::uint64_t generation;
    };

    template <int dim>
    class DoFCellRange
    {
      using Layout = DofLayoutHandle<dim, dim>;
      using Cursor = DoFCellCursor<dim>;

    public:
      DoFCellRange(std::shared_ptr<Layout> owner, const bool active_only)
        : owner(std::move(owner))
        , generation(this->owner->layout_generation())
        , active_only(active_only)
      {
        this->owner->native();
      }

      Cursor iterate() const
      {
        check_dof_generation(*owner, generation);
        return Cursor(owner, generation, active_only);
      }

    private:
      std::shared_ptr<Layout> owner;
      std::uint64_t generation;
      bool active_only;
    };
  } // namespace

  template <int dim>
  void
  register_dof_cells(nb::module_ &module, nb::class_<DofLayoutHandle<dim, dim>> &handler)
  {
    using Layout = DofLayoutHandle<dim, dim>;
    using Cell = DoFCellHandle<dim>;
    using Cursor = DoFCellCursor<dim>;
    using Range = DoFCellRange<dim>;

    nb::class_<Cell, TriangulationCellHandle<dim>>(module, "DoFCell")
      .def_prop_ro("dof_indices", &indices_array<Cell>, nb::rv_policy::reference)
      .def("triangulation_cell", &Cell::triangulation_cell)
      .def("get_dof_values", [](const Cell &cell, const nb::object &u) -> nb::object {
        const auto function = nb::module_::import_("dealii.model.objects").attr("Function");
        if (!nb::isinstance(u, function))
          throw nb::type_error("Expected a dealii Function");
        return u.attr("_gather_dof_values")(nb::cast(cell.dof_handler()),
                                            nb::cast(indices_array(cell)));
      }, nb::arg("u"));

    nb::class_<Cursor>(module, "_DoFCellIterator")
      .def("__iter__", [](Cursor &self) -> Cursor & { return self; },
           nb::rv_policy::reference_internal)
      .def("__next__", &Cursor::next);

    nb::class_<Range>(module, "_DoFCellRange")
      .def("__iter__", &Range::iterate);

    handler
      .def("active_cells", [](std::shared_ptr<Layout> owner) {
        return Range(std::move(owner), true);
      })
      .def("cells", [](std::shared_ptr<Layout> owner) {
        return Range(std::move(owner), false);
      });

    if constexpr (dim == 2)
      {
        nb::class_<DoFLevelCell, TriangulationCellHandle<2>>(module, "DoFLevelCell")
          .def_prop_ro("dof_indices", &indices_array<DoFLevelCell>, nb::rv_policy::reference)
          .def("get_mg_dof_indices", &indices_array<DoFLevelCell>, nb::rv_policy::reference)
          .def("triangulation_cell", &DoFLevelCell::triangulation_cell);
        nb::class_<LevelCellCursor>(module, "_DoFLevelCellIterator")
          .def("__iter__", [](LevelCellCursor &self) -> LevelCellCursor & { return self; },
               nb::rv_policy::reference_internal)
          .def("__next__", &LevelCellCursor::next);
        nb::class_<LevelCellRange>(module, "_DoFLevelCellRange")
          .def("__iter__", &LevelCellRange::iterate);
        handler.def("cells", [](std::shared_ptr<Layout> owner, std::int64_t level) {
          return LevelCellRange(std::move(owner), level);
        }, nb::arg("level"));
      }
  }

  template void register_dof_cells(nb::module_ &, nb::class_<DofLayoutHandle<2, 2>> &);
  template void register_dof_cells(nb::module_ &, nb::class_<DofLayoutHandle<3, 3>> &);
} // namespace py_dealii
