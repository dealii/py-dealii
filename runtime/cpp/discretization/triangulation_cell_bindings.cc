#include "triangulation_cell_bindings.h"
#include "triangulation_cells.h"

#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <stdexcept>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    std::uint64_t
    boundary_id(const nb::handle value)
    {
      const auto integer = nb::module_::import_("numbers").attr("Integral");
      const int valid = PyObject_IsInstance(value.ptr(), integer.ptr());
      if (valid < 0)
        throw nb::python_error();
      if (!valid || PyBool_Check(value.ptr()))
        throw nb::type_error("boundary_id must be an integer");
      const auto index = nb::steal<nb::object>(PyNumber_Index(value.ptr()));
      if (!index.is_valid())
        throw nb::python_error();
      const auto id = PyLong_AsUnsignedLongLong(index.ptr());
      if (PyErr_Occurred())
        {
          PyErr_Clear();
          throw std::invalid_argument("boundary_id is outside the native boundary ID range");
        }
      return id;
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

    class CellCursor
    {
    public:
      CellCursor(std::shared_ptr<Mesh> owner,
                 const std::uint64_t generation,
                 const bool active_only)
        : owner(std::move(owner))
        , generation(generation)
        , active_only(active_only)
        , cursor(begin(this->owner->native(), active_only))
      {}

      TriangulationCell
      next()
      {
        if (exhausted)
          throw nb::stop_iteration();
        check_triangulation_generation(*owner, generation);
        if (cursor == owner->native().end())
          {
            exhausted = true;
            throw nb::stop_iteration();
          }
        TriangulationCell cell(owner, cursor, generation);
        if (active_only)
          {
            NativeTriangulation::active_cell_iterator active(cursor);
            cursor = ++active;
          }
        else
          ++cursor;
        return cell;
      }

    private:
      static NativeTriangulation::cell_iterator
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
      NativeTriangulation::cell_iterator cursor;
      bool exhausted = false;
    };

    class CellRange
    {
    public:
      CellRange(std::shared_ptr<Mesh> owner, const bool active_only)
        : owner(std::move(owner))
        , generation(this->owner->generation())
        , active_only(active_only)
      {}

      CellCursor
      iterate() const
      {
        check_triangulation_generation(*owner, generation);
        return CellCursor(owner, generation, active_only);
      }

    private:
      std::shared_ptr<Mesh> owner;
      std::uint64_t generation;
      bool active_only;
    };
  } // namespace

  void
  register_triangulation_cells(nb::module_ &module, nb::class_<Mesh> &triangulation)
  {
    nb::class_<TriangulationFace>(module, "TriangulationFace")
      .def_prop_ro("center", &TriangulationFace::center)
      .def_prop_ro("at_boundary", &TriangulationFace::at_boundary)
      .def_prop_ro("n_children", &TriangulationFace::n_children)
      .def_prop_rw("boundary_id", &TriangulationFace::boundary_id, &set_boundary_id)
      .def("set_boundary_id", &set_boundary_id, nb::arg("boundary_id"));

    nb::class_<TriangulationCell>(module, "TriangulationCell")
      .def_prop_ro("id", &TriangulationCell::id)
      .def_prop_ro("level", &TriangulationCell::level)
      .def_prop_ro("active_cell_index", &TriangulationCell::active_cell_index)
      .def_prop_ro("center", &TriangulationCell::center)
      .def_prop_ro("vertices", &TriangulationCell::vertices)
      .def_prop_ro("diameter", &TriangulationCell::diameter)
      .def_prop_ro("measure", &TriangulationCell::measure)
      .def_prop_ro("material_id", &TriangulationCell::material_id)
      .def_prop_ro("has_children", &TriangulationCell::has_children)
      .def("children", &TriangulationCell::children)
      .def("faces", &TriangulationCell::faces)
      .def("face", &TriangulationCell::face, nb::arg("f"))
      .def("neighbor", &TriangulationCell::neighbor, nb::arg("f"))
      .def("neighbor_is_coarser", &TriangulationCell::neighbor_is_coarser, nb::arg("f"))
      .def("neighbor_face_no", &TriangulationCell::neighbor_face_no, nb::arg("f"))
      .def("neighbor_of_coarser_neighbor", &TriangulationCell::neighbor_of_coarser_neighbor,
           nb::arg("f"))
      .def("neighbor_child_on_subface", &TriangulationCell::neighbor_child_on_subface,
           nb::arg("f"), nb::arg("s"))
      .def_prop_ro("refine_flag", &TriangulationCell::refine_flag)
      .def_prop_ro("coarsen_flag", &TriangulationCell::coarsen_flag)
      .def("set_refine_flag", &TriangulationCell::set_refine_flag)
      .def("clear_refine_flag", &TriangulationCell::clear_refine_flag)
      .def("set_coarsen_flag", &TriangulationCell::set_coarsen_flag)
      .def("clear_coarsen_flag", &TriangulationCell::clear_coarsen_flag);

    nb::class_<CellCursor>(module, "_TriangulationCellIterator")
      .def("__iter__", [](CellCursor &self) -> CellCursor & { return self; },
           nb::rv_policy::reference_internal)
      .def("__next__", &CellCursor::next);

    nb::class_<CellRange>(module, "_TriangulationCellRange")
      .def("__iter__", &CellRange::iterate);

    triangulation
      .def("active_cells", [](std::shared_ptr<Mesh> owner) {
        return CellRange(std::move(owner), true);
      })
      .def("cells", [](std::shared_ptr<Mesh> owner) {
        return CellRange(std::move(owner), false);
      })
      .def("_active_face_segments", &active_face_segments)
      .def("mark_boundary", &mark_boundary, nb::arg("predicate"), nb::kw_only(),
           nb::arg("boundary_id"));
  }
} // namespace py_dealii
