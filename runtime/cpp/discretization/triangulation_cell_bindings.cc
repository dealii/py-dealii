#include "triangulation_cell_bindings.h"
#include "triangulation_cells.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <stdexcept>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    std::uint64_t
    face_id(const nb::handle value, const char *name, const char *range_error)
    {
      const auto integer = nb::module_::import_("numbers").attr("Integral");
      const int valid = PyObject_IsInstance(value.ptr(), integer.ptr());
      if (valid < 0)
        throw nb::python_error();
      if (!valid || PyBool_Check(value.ptr()))
        throw nb::type_error(name);
      const auto index = nb::steal<nb::object>(PyNumber_Index(value.ptr()));
      if (!index.is_valid())
        throw nb::python_error();
      const auto id = PyLong_AsUnsignedLongLong(index.ptr());
      if (PyErr_Occurred())
        {
          PyErr_Clear();
          throw std::invalid_argument(range_error);
        }
      return id;
    }

    std::uint64_t
    boundary_id(const nb::handle value)
    {
      return face_id(value,
                     "boundary_id must be an integer",
                     "boundary_id is outside the native boundary ID range");
    }

    void
    set_manifold_id(const TriangulationFace &face, const nb::handle id)
    {
      face.set_manifold_id(face_id(id,
                                   "manifold_id must be an integer",
                                   "manifold_id is outside the native manifold ID range"));
    }

    void
    set_boundary_id(const TriangulationFace &face, const nb::handle id)
    {
      face.set_boundary_id(boundary_id(id));
    }

    void
    mark_boundary(const std::shared_ptr<Mesh> &owner,
                  const nb::callable &predicate,
                  const nb::handle id)
    {
      TriangulationFace::mark_boundary(owner, [&](const CellPoint &point) {
        const auto result = predicate(point);
        const int matched = PyObject_IsTrue(result.ptr());
        if (matched < 0)
          throw nb::python_error();
        return matched == 1;
      }, boundary_id(id));
    }

    void
    create_with_removed_cells(Mesh &destination, const std::shared_ptr<Mesh> &source,
                              const std::vector<nb::object> &cells)
    {
      std::set<NativeTriangulation::active_cell_iterator> removed;
      for (const auto &object : cells)
        {
          if (!nb::isinstance<TriangulationCell>(object))
            throw nb::type_error("cells_to_remove must contain triangulation cell handles");
          const auto &cell = nb::cast<const TriangulationCell &>(object);
          if (cell.triangulation() != source)
            throw std::invalid_argument("a selected cell belongs to a different triangulation");
          const auto &native = cell.native();
          if (!native->is_active())
            throw std::invalid_argument("cells_to_remove must contain active cells");
          if (!removed.emplace(native).second)
            throw std::invalid_argument("cells_to_remove contains a duplicate cell");
        }
      destination.create_triangulation_with_removed_cells(*source, removed);
    }

    template <int dim>
    class CellCursor
    {
      using Mesh = TriangulationHandle<dim, dim>;
      using NativeTriangulation = dealii::Triangulation<dim>;
      using Cell = TriangulationCellHandle<dim>;

    public:
      CellCursor(std::shared_ptr<Mesh> owner,
                 const std::uint64_t generation,
                 const bool active_only,
                 const std::optional<unsigned int> level)
        : owner(std::move(owner))
        , generation(generation)
        , active_only(active_only)
        , cursor(begin(this->owner->native(), active_only))
        , finish(this->owner->native().end())
      {
        if (level)
          {
            cursor = this->owner->native().begin_active(*level);
            finish = this->owner->native().end_active(*level);
          }
      }

      Cell
      next()
      {
        if (exhausted)
          throw nb::stop_iteration();
        check_triangulation_generation(*owner, generation);
        if (cursor == finish)
          {
            exhausted = true;
            throw nb::stop_iteration();
          }
        Cell cell(owner, cursor, generation);
        if (active_only)
          {
            typename NativeTriangulation::active_cell_iterator active(cursor);
            cursor = ++active;
          }
        else
          ++cursor;
        return cell;
      }

    private:
      static typename NativeTriangulation::cell_iterator
      begin(const NativeTriangulation &tria, const bool active_only)
      {
        if (tria.n_levels() == 0)
          return tria.end();
        if (active_only)
          return tria.begin_active();
        return tria.begin();
      }

      std::shared_ptr<Mesh> owner;
      std::uint64_t generation;
      bool active_only;
      typename NativeTriangulation::cell_iterator cursor;
      typename NativeTriangulation::cell_iterator finish;
      bool exhausted = false;
    };

    template <int dim>
    class CellRange
    {
      using Mesh = TriangulationHandle<dim, dim>;
      using Cursor = CellCursor<dim>;

    public:
      CellRange(std::shared_ptr<Mesh> owner, const bool active_only,
                const std::optional<unsigned int> level = std::nullopt)
        : owner(std::move(owner))
        , generation(this->owner->generation())
        , active_only(active_only)
        , level(level)
      {
        if (level && *level >= this->owner->native().n_levels())
          throw std::out_of_range("active cell level is out of range");
      }

      Cursor
      iterate() const
      {
        check_triangulation_generation(*owner, generation);
        return Cursor(owner, generation, active_only, level);
      }

    private:
      std::shared_ptr<Mesh> owner;
      std::uint64_t generation;
      bool active_only;
      std::optional<unsigned int> level;
    };
  } // namespace

  template <int dim>
  void
  register_triangulation_cells(nb::module_ &module,
                               nb::class_<TriangulationHandle<dim, dim>> &triangulation)
  {
    using Mesh = TriangulationHandle<dim, dim>;
    using Cell = TriangulationCellHandle<dim>;
    using Cursor = CellCursor<dim>;
    using Range = CellRange<dim>;

    if constexpr (dim == 2)
      nb::class_<TriangulationFace>(module, "TriangulationFace")
        .def_prop_ro("center", &TriangulationFace::center)
        .def_prop_ro("at_boundary", &TriangulationFace::at_boundary)
        .def_prop_ro("n_children", &TriangulationFace::n_children)
        .def_prop_rw("boundary_id", &TriangulationFace::boundary_id, &set_boundary_id)
        .def("set_boundary_id", &set_boundary_id, nb::arg("boundary_id"))
        .def_prop_rw("manifold_id", &TriangulationFace::manifold_id, &set_manifold_id)
        .def("set_manifold_id", &set_manifold_id, nb::arg("manifold_id"));

    nb::class_<Cell> cell(module, "TriangulationCell");
    cell.def_prop_ro("dim", [](const Cell &) { return dim; })
      .def_prop_ro("spacedim", [](const Cell &) { return dim; })
      .def_prop_ro("id", &Cell::id)
      .def_prop_ro("level", &Cell::level)
      .def_prop_ro("active_cell_index", &Cell::active_cell_index)
      .def_prop_ro("center", &Cell::center)
      .def_prop_ro("vertices", &Cell::vertices)
      .def_prop_ro("diameter", &Cell::diameter)
      .def_prop_ro("measure", &Cell::measure)
      .def_prop_ro("material_id", &Cell::material_id)
      .def_prop_ro("subdomain_id", [](const Cell &cell) {
        const auto &native = cell.native();
        if (!native->is_active())
          throw std::invalid_argument("subdomain_id requires an active cell");
        return native->subdomain_id();
      })
      .def("is_locally_owned", [](const Cell &cell) { return cell.native()->is_locally_owned(); })
      .def_prop_ro("has_children", &Cell::has_children)
      .def("children", &Cell::children);

    if constexpr (dim == 2)
      cell.def("faces", &Cell::faces)
        .def("face", &Cell::face, nb::arg("f"))
        .def("neighbor", &Cell::neighbor, nb::arg("f"))
        .def("neighbor_is_coarser", &Cell::neighbor_is_coarser, nb::arg("f"))
        .def("neighbor_face_no", &Cell::neighbor_face_no, nb::arg("f"))
        .def("neighbor_of_coarser_neighbor", &Cell::neighbor_of_coarser_neighbor,
             nb::arg("f"))
        .def("neighbor_child_on_subface", &Cell::neighbor_child_on_subface,
             nb::arg("f"), nb::arg("s"))
        .def_prop_ro("refine_flag", &Cell::refine_flag)
        .def_prop_ro("coarsen_flag", &Cell::coarsen_flag)
        .def("set_refine_flag", &Cell::set_refine_flag)
        .def("clear_refine_flag", &Cell::clear_refine_flag)
        .def("set_coarsen_flag", &Cell::set_coarsen_flag)
        .def("clear_coarsen_flag", &Cell::clear_coarsen_flag);

    nb::class_<Cursor>(module, "_TriangulationCellIterator")
      .def("__iter__", [](Cursor &self) -> Cursor & { return self; },
           nb::rv_policy::reference_internal)
      .def("__next__", &Cursor::next);

    nb::class_<Range>(module, "_TriangulationCellRange")
      .def("__iter__", &Range::iterate);

    triangulation
      .def("active_cells", [](std::shared_ptr<Mesh> owner) {
        return Range(std::move(owner), true);
      })
      .def("active_cells_on_level", [](std::shared_ptr<Mesh> owner, const unsigned int level) {
        return Range(std::move(owner), true, level);
      }, nb::arg("level").noconvert())
      .def("cells", [](std::shared_ptr<Mesh> owner) {
        return Range(std::move(owner), false);
      });
    if constexpr (dim == 2)
      triangulation.def("_active_face_segments", &active_face_segments)
        .def("create_triangulation_with_removed_cells", &create_with_removed_cells,
             nb::arg("source"), nb::arg("cells_to_remove"))
        .def("_mapped_active_face_segments", &mapped_active_face_segments, nb::arg("mapping"))
        .def("mark_boundary", &mark_boundary, nb::arg("predicate"), nb::kw_only(),
             nb::arg("boundary_id"));
  }

  template void register_triangulation_cells(nb::module_ &, nb::class_<TriangulationHandle<2, 2>> &);
  template void register_triangulation_cells(nb::module_ &, nb::class_<TriangulationHandle<3, 3>> &);
} // namespace py_dealii
