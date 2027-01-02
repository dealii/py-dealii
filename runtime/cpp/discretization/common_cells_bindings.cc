#include "common_cells.h"
#include "dof_cells.h"

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>

#include <type_traits>

namespace py_dealii
{
  namespace nb = nanobind;

  namespace
  {
    template <int dim, class Owner>
    class CommonCellCursor
    {
      using Mesh = TriangulationHandle<dim, dim>;
      static constexpr bool from_mesh = std::is_same_v<Owner, Mesh>;
      using CellIterator = typename Owner::Native::cell_iterator;
      using CellHandle = std::conditional_t<from_mesh, TriangulationCellHandle<dim>,
                                           DoFCellHandle<dim>>;

      struct Snapshot
      {
        std::shared_ptr<Owner> owner;
        std::shared_ptr<Mesh> mesh;
        std::uint64_t topology;
        std::uint64_t geometry;
        std::uint64_t layout = 0;

        explicit Snapshot(std::shared_ptr<Owner> value)
          : owner(std::move(value)), mesh(get_mesh(owner)), topology(mesh->generation()),
            geometry(mesh->geometry_generation())
        {
          if constexpr (!from_mesh)
            layout = owner->layout_generation();
        }

        static std::shared_ptr<Mesh> get_mesh(const std::shared_ptr<Owner> &owner)
        {
          if constexpr (from_mesh)
            return owner;
          else
            return owner->triangulation();
        }

        void validate() const
        {
          check_triangulation_generation(*mesh, topology);
          if (geometry != mesh->geometry_generation())
            throw std::invalid_argument("the mesh geometry changed during common-cell traversal");
          if constexpr (!from_mesh)
            check_dof_generation(*owner, layout);
        }

        CellHandle cell(const CellIterator &iterator) const
        {
          if constexpr (from_mesh)
            return {owner, iterator, topology};
          else
            return {owner, iterator, layout};
        }
      };

    public:
      CommonCellCursor(std::shared_ptr<Owner> first, std::shared_ptr<Owner> second,
                       const bool active)
        : left(std::move(first)), right(std::move(second))
      {
        const auto finest = finest_common_cells<dim>(left.owner->native(), right.owner->native());
        visit_common_regions<dim>(finest, [&](const auto &region) {
          if (active)
            pairs.push_back(region.cells);
        });
        if (!active)
          pairs.assign(finest.begin(), finest.end());
      }

      std::pair<CellHandle, CellHandle> next()
      {
        left.validate();
        right.validate();
        if (row == pairs.size())
          throw nb::stop_iteration();
        const auto &[first, second] = pairs[row];
        auto result = std::pair{left.cell(first), right.cell(second)};
        ++row;
        return result;
      }

    private:
      Snapshot left;
      Snapshot right;
      std::vector<std::pair<CellIterator, CellIterator>> pairs;
      std::size_t row = 0;
    };

    template <int dim, class Owner>
    void register_cursor(nb::module_ &module, const char *name)
    {
      using Cursor = CommonCellCursor<dim, Owner>;
      nb::class_<Cursor>(module, name)
        .def(nb::init<std::shared_ptr<Owner>, std::shared_ptr<Owner>, bool>())
        .def("__iter__", [](Cursor &cursor) -> Cursor & { return cursor; },
             nb::rv_policy::reference_internal)
        .def("__next__", &Cursor::next);
    }
  } // namespace

  template <int dim>
  void
  register_common_cells(nb::module_ &module)
  {
    register_cursor<dim, TriangulationHandle<dim, dim>>(module, "_CommonMeshCells");
    register_cursor<dim, DofLayoutHandle<dim, dim>>(module, "_CommonDofCells");
  }

  template void register_common_cells<2>(nb::module_ &);
  template void register_common_cells<3>(nb::module_ &);
} // namespace py_dealii
