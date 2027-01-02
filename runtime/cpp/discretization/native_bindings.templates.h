#ifndef PY_DEALII_NATIVE_BINDINGS_TEMPLATES_H
#define PY_DEALII_NATIVE_BINDINGS_TEMPLATES_H

#include "finite_element_system.h"
#include "native_types.h"
#include "mapping_q_cache.h"

#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_raviart_thomas.h>
#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_tools_geometry.h>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  inline auto
  own_dof_permutation(std::vector<dealii::types::global_dof_index> permutation)
  {
    using Index = dealii::types::global_dof_index;
    using Indices = std::vector<Index>;
    auto indices = std::make_unique<Indices>(std::move(permutation));
    auto *storage = indices.get();
    nb::capsule owner(storage, [](void *p) noexcept { delete static_cast<Indices *>(p); });
    indices.release();
    return nb::ndarray<nb::numpy, Index, nb::ndim<1>>(
      storage->data(), {storage->size()}, owner);
  }

  inline void
  check_count_grouping(const std::vector<unsigned int> &target,
                       const unsigned int count,
                       const char *name)
  {
    if (!target.empty() && target.size() != count)
      throw std::invalid_argument(std::string(name) + " must contain one entry per source group");
    if (std::find(target.begin(), target.end(), std::numeric_limits<unsigned int>::max()) !=
        target.end())
      throw std::invalid_argument(std::string(name) + " contains an invalid group index");
  }

  template <int dim, int spacedim>
  auto
  register_discretization(nb::module_ &module)
  {
    using Mesh = TriangulationHandle<dim, spacedim>;
    using DofLayout = DofLayoutHandle<dim, spacedim>;
    using Element = dealii::FiniteElement<dim, spacedim>;
    using Mapping = dealii::Mapping<dim, spacedim>;
    using PolynomialMapping = dealii::MappingQ<dim, spacedim>;
    using LinearQuadMapping = dealii::MappingQ1<dim, spacedim>;
    using ScalarElement = dealii::FE_Q<dim, spacedim>;
    using GeometryElement = dealii::FE_Nothing<dim, spacedim>;
    using SystemElement = dealii::FESystem<dim, spacedim>;

    auto triangulation = nb::class_<Mesh>(module, "Triangulation", nb::is_weak_referenceable());
    triangulation.def(nb::init<>())
      .def_prop_ro("dim", [](const Mesh &) { return Mesh::dimension; })
      .def_prop_ro("spacedim", [](const Mesh &) { return Mesh::space_dimension; })
      .def_prop_ro("generation", &Mesh::generation)
      .def("reference_cell", &Mesh::reference_cell)
      .def("get_default_mapping", [](const Mesh &mesh) -> const Mapping & {
        mesh.native_reference_cell();
        // deal.II owns the shared default for this reference cell.
        return dealii::get_default_linear_mapping(mesh.native());
      }, nb::rv_policy::reference)
      .def("validate_mapping", &Mesh::validate_mapping, nb::arg("mapping"))
      .def("validate_mapping_compatibility", &Mesh::validate_mapping_compatibility,
           nb::arg("mapping"))
      .def("refine_global", &Mesh::refine_global)
      .def("n_active_cells", [](const Mesh &mesh) {
        return mesh.native().n_active_cells();
      })
      .def("n_levels", [](const Mesh &mesh) { return mesh.native().n_levels(); })
      .def("cell_diameters", [](const Mesh &mesh) {
        std::vector<double> diameters(mesh.native().n_active_cells());
        for (const auto &cell : mesh.native().active_cell_iterators())
          diameters[cell->active_cell_index()] = cell->diameter();
        return diameters;
      })
      .def("_minimal_cell_diameter", [](const Mesh &mesh, const Mapping &mapping) {
        return dealii::GridTools::minimal_cell_diameter(mesh.native(), mapping);
      }, nb::arg("mapping"))
      .def("_maximal_cell_diameter", [](const Mesh &mesh, const Mapping &mapping) {
        return dealii::GridTools::maximal_cell_diameter(mesh.native(), mapping);
      }, nb::arg("mapping"))
      .def("boundary_ids", &Mesh::boundary_ids);

    if constexpr (dim == spacedim)
      triangulation.def("subdivided_hyper_rectangle", &Mesh::subdivided_hyper_rectangle,
                        nb::arg("repetitions"), nb::arg("p1"), nb::arg("p2"),
                        nb::arg("colorize") = false);

    if constexpr (dim == 2 && spacedim == 2)
      triangulation
        .def("generate_unit_square", &Mesh::generate_unit_square,
             nb::arg("nx") = 1, nb::arg("ny") = 1, nb::kw_only(),
             nb::arg("colorize") = false)
        .def("subdivided_hyper_rectangle_with_simplices",
             &Mesh::subdivided_hyper_rectangle_with_simplices,
             nb::arg("repetitions"), nb::arg("p1"), nb::arg("p2"),
             nb::arg("colorize") = false)
        .def("hyper_ball", &Mesh::hyper_ball, nb::arg("center"), nb::arg("radius"))
        .def("prepare_coarsening_and_refinement", &Mesh::prepare_coarsening_and_refinement)
        .def("execute_coarsening_and_refinement", &Mesh::execute_coarsening_and_refinement);

    nb::class_<Mapping>(module, "Mapping")
      .def_prop_ro("dim", [](const Mapping &) { return dim; })
      .def_prop_ro("spacedim", [](const Mapping &) { return spacedim; });

    const auto checked_mapping_degree = [](const nb::handle degree) {
      if (PyBool_Check(degree.ptr()) || !PyIndex_Check(degree.ptr()))
        throw nb::type_error("MappingQ degree must be a positive integer");
      const auto integer = nb::steal<nb::object>(PyNumber_Index(degree.ptr()));
      if (!integer.is_valid())
        nb::raise_python_error();
      const auto value = PyLong_AsUnsignedLong(integer.ptr());
      if (PyErr_Occurred())
        nb::raise_python_error();
      if (value == 0 || value > std::numeric_limits<unsigned int>::max())
        throw nb::value_error("MappingQ degree is outside the positive native range");
      return static_cast<unsigned int>(value);
    };

    nb::class_<PolynomialMapping, Mapping>(module, "MappingQ")
      .def(nb::new_([checked_mapping_degree](const nb::handle degree) {
        return std::make_unique<PolynomialMapping>(checked_mapping_degree(degree));
      }), nb::arg("degree"))
      .def_prop_ro("degree", &PolynomialMapping::get_degree);

    nb::class_<LinearQuadMapping, PolynomialMapping>(module, "MappingQ1")
      .def(nb::init<>());

    if constexpr (dim == 2 && spacedim == 2)
      nb::class_<CheckedMappingQCache, PolynomialMapping>(module, "MappingQCache")
        .def(nb::new_([checked_mapping_degree](const nb::handle degree) {
          return std::make_unique<CheckedMappingQCache>(checked_mapping_degree(degree));
        }), nb::arg("degree"))
        .def("initialize", [](CheckedMappingQCache &cache,
                              std::shared_ptr<const PolynomialMapping> mapping,
                              const nb::handle triangulation) {
          std::shared_ptr<const Mesh> mesh;
          if (!nb::hasattr(triangulation, "_handle") ||
              !nb::try_cast(triangulation.attr("_handle"), mesh))
            throw nb::type_error("MappingQCache.initialize expects a (2, 2) Triangulation");
          cache.initialize_checked(std::move(mapping), std::move(mesh));
        }, nb::arg("mapping"), nb::arg("triangulation"));

    nb::class_<Element>(module, "FiniteElement", nb::is_weak_referenceable())
      .def_prop_ro("dim", [](const Element &) { return Element::dimension; })
      .def_prop_ro("spacedim", [](const Element &) { return Element::space_dimension; })
      .def_prop_ro("degree", [](const Element &fe) { return fe.degree; })
      .def_prop_ro("n_components", [](const Element &fe) {
        return fe.n_components();
      })
      .def_prop_ro("n_blocks", [](const Element &fe) { return fe.n_blocks(); })
      .def("system_to_block_index", [](const Element &fe, const unsigned int i) {
        if (i >= fe.n_dofs_per_cell())
          throw nb::index_error("finite-element local DoF index is out of range");
        return fe.system_to_block_index(i);
      }, nb::arg("index"))
      .def("n_dofs_per_cell", [](const Element &fe) {
        return fe.n_dofs_per_cell();
      })
      .def("_unit_support_points", [](const Element &fe) {
        if (fe.n_components() != 1 || !fe.has_support_points() || fe.n_dofs_per_cell() == 0)
          throw std::invalid_argument("UFL interpolation requires a scalar nodal finite element");
        const auto &points = fe.get_unit_support_points();
        std::vector<std::array<double, dim>> result(points.size());
        for (std::size_t i = 0; i < points.size(); ++i)
          for (unsigned int axis = 0; axis < dim; ++axis)
            result[i][axis] = points[i][axis];
        return result;
      });

    nb::class_<ScalarElement, Element>(module, "FE_Q")
      .def(nb::new_([](const nb::typed<nb::handle, nb::int_> degree) {
        if (PyBool_Check(degree.ptr()) || !PyIndex_Check(degree.ptr()))
          throw nb::type_error("FE_Q degree must be an integer");
        unsigned int value = 0;
        if (!nb::try_cast(degree, value) || value == 0)
          throw std::invalid_argument("FE_Q needs a positive degree representable by the native unsigned integer type");
        return std::make_unique<ScalarElement>(value);
      }), nb::arg("degree"));

    if constexpr (dim == 2 && spacedim == 2)
      {
        using RaviartThomas = dealii::FE_RaviartThomas<dim>;
        nb::class_<RaviartThomas, Element>(module, "FE_RaviartThomas",
          "A nonprimitive Raviart–Thomas vector element on planar quadrilaterals.")
          .def(nb::new_([](const nb::typed<nb::handle, nb::int_> order) {
            if (PyBool_Check(order.ptr()) || !PyIndex_Check(order.ptr()))
              throw nb::type_error("FE_RaviartThomas order must be an integer");
            unsigned int value = 0;
            if (!nb::try_cast(order, value) || value > 1)
              throw std::invalid_argument("FE_RaviartThomas supports orders 0 and 1");
            return std::make_unique<RaviartThomas>(value);
          }), nb::arg("order"))
          .def_prop_ro("order", [](const RaviartThomas &element) { return element.degree - 1; });
      }

    using DiscontinuousElement = dealii::FE_DGQ<dim, spacedim>;
    nb::class_<DiscontinuousElement, Element>(module, "FE_DGQ",
      "A scalar discontinuous tensor-product Lagrange element, including degree zero.")
      .def(nb::new_([](const nb::typed<nb::handle, nb::int_> degree) {
        if (PyBool_Check(degree.ptr()) || !PyIndex_Check(degree.ptr()))
          throw nb::type_error("FE_DGQ degree must be an integer");
        unsigned int value = 0;
        if (!nb::try_cast(degree, value) || value == std::numeric_limits<unsigned int>::max())
          throw std::invalid_argument("FE_DGQ degree is outside the nonnegative native range");
        return std::make_unique<DiscontinuousElement>(value);
      }), nb::arg("degree"));

    nb::class_<GeometryElement, Element>(module, "FE_Nothing")
      .def(nb::init<>());

    if constexpr (dim == 2 && spacedim == 2)
      nb::class_<dealii::FE_SimplexP<dim, spacedim>, Element>(module, "FE_SimplexP")
        .def(nb::new_([](const unsigned int degree) {
          if (degree != 1 && degree != 2)
            throw std::invalid_argument("FE_SimplexP supports degrees 1 and 2");
          return std::make_unique<dealii::FE_SimplexP<dim, spacedim>>(degree);
        }), nb::arg("degree"));

    if constexpr (dim == 2 && spacedim == 2)
      {
        using SimplexDG = dealii::FE_SimplexDGP<dim, spacedim>;
        nb::class_<SimplexDG, Element>(module, "FE_SimplexDGP",
          "A scalar discontinuous Lagrange triangle element of degree zero through three.")
          .def(nb::new_([](const nb::typed<nb::handle, nb::int_> degree) {
            if (PyBool_Check(degree.ptr()) || !PyIndex_Check(degree.ptr()))
              throw nb::type_error("FE_SimplexDGP degree must be an integer");
            unsigned int value = 0;
            if (!nb::try_cast(degree, value) || value > 3)
              throw std::invalid_argument("FE_SimplexDGP supports degrees 0 through 3");
            return std::make_unique<SimplexDG>(value);
          }), nb::arg("degree"));
      }

    const auto checked_base = [](const nb::handle base) -> const Element & {
      const Element *element = nullptr;
      if (nb::try_cast(base, element) && element)
        {
          if (dynamic_cast<const ScalarElement *>(element) ||
              dynamic_cast<const DiscontinuousElement *>(element))
            return *element;
          if constexpr (dim == 2 && spacedim == 2)
            if (dynamic_cast<const dealii::FE_RaviartThomas<dim> *>(element))
              return *element;
        }
      if (nb::hasattr(base, "dim") && nb::hasattr(base, "spacedim"))
        {
          const auto actual_dim = nb::cast<int>(base.attr("dim"));
          const auto actual_spacedim = nb::cast<int>(base.attr("spacedim"));
          if (actual_dim != dim || actual_spacedim != spacedim)
            throw std::invalid_argument(
              "FESystem expects dimensions (" + std::to_string(dim) + ", " +
              std::to_string(spacedim) + "), got (" + std::to_string(actual_dim) + ", " +
              std::to_string(actual_spacedim) + ")");
        }
      throw nb::type_error("FESystem expects a native FE_Q, FE_DGQ, or Raviart–Thomas base element");
    };
    const auto checked_multiplicity = [](const nb::handle count,
                                         const unsigned int dofs_per_copy,
                                         unsigned int &remaining_dofs) {
      if (PyBool_Check(count.ptr()) || !PyIndex_Check(count.ptr()))
        throw nb::type_error("FESystem multiplicity must be an integer");
      unsigned int value = 0;
      if (!nb::try_cast(count, value) || value == 0 || value > remaining_dofs / dofs_per_copy)
        throw std::invalid_argument(
          "FESystem needs a positive multiplicity and representable local DoF count");
      remaining_dofs -= value * dofs_per_copy;
      return value;
    };
    const auto make_system = [checked_multiplicity](
                               const Element &base, const nb::handle multiplicity) {
      unsigned int remaining_dofs = std::numeric_limits<unsigned int>::max();
      return std::make_unique<SystemElement>(
        base, checked_multiplicity(multiplicity, base.n_dofs_per_cell(), remaining_dofs));
    };
    auto system = nb::class_<SystemElement, Element>(module, "FESystem");
    system
      .def(nb::new_([checked_base, make_system](
                      const nb::handle base,
                      const nb::typed<nb::handle, nb::int_> multiplicity) {
        const auto &element = checked_base(base);
        if (!dynamic_cast<const ScalarElement *>(&element) &&
            !dynamic_cast<const DiscontinuousElement *>(&element))
          throw nb::type_error("a one-base FESystem expects a native FE_Q or FE_DGQ element");
        return make_system(element, multiplicity);
      }), nb::arg("base_element"), nb::arg("multiplicity"))
      .def(nb::new_([checked_base, checked_multiplicity](
                      const nb::handle first_base, const nb::handle first_multiplicity,
                      const nb::args &remaining_pairs) {
        if (remaining_pairs.size() == 0 || remaining_pairs.size() % 2 != 0)
          throw nb::type_error("FESystem expects complete (base element, multiplicity) pairs");
        std::vector<const Element *> bases;
        std::vector<unsigned int> multiplicities;
        unsigned int remaining_dofs = std::numeric_limits<unsigned int>::max();
        const auto append = [&](const nb::handle candidate, const nb::handle count) {
          const auto &base = checked_base(candidate);
          bases.push_back(&base);
          multiplicities.push_back(
            checked_multiplicity(count, base.n_dofs_per_cell(), remaining_dofs));
        };
        append(first_base, first_multiplicity);
        for (std::size_t i = 0; i < remaining_pairs.size(); i += 2)
          append(remaining_pairs[i], remaining_pairs[i + 1]);
        return std::make_unique<SystemElement>(bases, multiplicities);
      }))
      .def_prop_ro("base_elements", [](const SystemElement &fe) {
        nb::list elements;
        for (unsigned int i = 0; i < fe.n_base_elements(); ++i)
          elements.append(nb::make_tuple(fe.base_element(i).degree, fe.element_multiplicity(i)));
        return nb::tuple(elements);
      })
      .def("base_element", [](const SystemElement &fe, const unsigned int i) -> const Element & {
        if (i >= fe.n_base_elements())
          throw nb::index_error("FESystem base element index is out of range");
        return fe.base_element(i);
      }, nb::arg("index"), nb::rv_policy::reference_internal)
      .def_prop_ro("is_mixed", &is_mixed_system<dim, spacedim>)
      .def_prop_ro("is_discontinuous", &is_discontinuous_system<dim, spacedim>)
      .def("system_to_component_index", [](const SystemElement &fe, const unsigned int i) {
        if (i >= fe.n_dofs_per_cell())
          throw nb::index_error("FESystem local DoF index is out of range");
        if (!fe.is_primitive(i))
          throw std::invalid_argument("the selected FESystem DoF is nonprimitive");
        return fe.system_to_component_index(i);
      }, nb::arg("index"))
      .def("system_to_base_index", [](const SystemElement &fe, const unsigned int i) {
        if (i >= fe.n_dofs_per_cell())
          throw nb::index_error("FESystem local DoF index is out of range");
        return fe.system_to_base_index(i);
      }, nb::arg("index"));
    nb::borrow<nb::class_<ScalarElement, Element>>(nb::type<ScalarElement>())
      .def("__pow__", make_system, nb::arg("multiplicity"), nb::is_operator());

    auto handler = nb::class_<DofLayout>(module, "DoFHandler");
    handler.def(nb::init<std::shared_ptr<Mesh>>(), nb::arg("triangulation"))
      .def_prop_ro("dim", [](const DofLayout &) { return DofLayout::dimension; })
      .def_prop_ro("spacedim", [](const DofLayout &) { return DofLayout::space_dimension; })
      .def_prop_ro("triangulation", &DofLayout::triangulation)
      .def_prop_ro("finite_element", &DofLayout::finite_element)
      .def_prop_ro("layout_generation", &DofLayout::layout_generation)
      .def("distribute_dofs", &DofLayout::distribute_dofs, nb::arg("element"))
      .def("_cuthill_mckee", [](DofLayout &layout) {
        return own_dof_permutation(layout.cuthill_mckee());
      })
      .def("_component_wise", [](DofLayout &layout, const std::vector<unsigned int> &target) {
        return own_dof_permutation(layout.component_wise(target));
      }, nb::arg("target_component"))
      .def("_block_wise", [](DofLayout &layout) {
        return own_dof_permutation(layout.block_wise());
      })
      .def("_system_field_indices", [](const DofLayout &layout) {
        using Index = dealii::types::global_dof_index;
        const auto &native = layout.native();
        const auto *fe = dynamic_cast<const SystemElement *>(&native.get_fe());
        if (!fe || !is_mixed_system(*fe))
          throw std::invalid_argument("field indices require a mixed FESystem layout");
        const auto invalid = dealii::numbers::invalid_unsigned_int;
        std::vector<unsigned int> fields(native.n_dofs(), invalid);
        std::vector<Index> local(fe->n_dofs_per_cell());
        std::vector<unsigned int> local_fields(local.size());
        for (unsigned int i = 0; i < local_fields.size(); ++i)
          local_fields[i] = fe->system_to_base_index(i).first.first;
        for (const auto &cell : native.active_cell_iterators())
          {
            cell->get_dof_indices(local);
            for (unsigned int i = 0; i < local.size(); ++i)
              {
                auto &field = fields[local[i]];
                if (field != invalid && field != local_fields[i])
                  throw std::logic_error("a mixed DoF belongs to more than one field");
                field = local_fields[i];
              }
          }
        std::vector<std::vector<Index>> result(fe->n_base_elements());
        for (Index i = 0; i < fields.size(); ++i)
          {
            if (fields[i] == invalid)
              throw std::logic_error("a mixed DoF has no field");
            result[fields[i]].push_back(i);
          }
        return result;
      })
      .def("n_dofs", [](const DofLayout &layout) { return layout.native().n_dofs(); });
    if constexpr (dim == 2 && spacedim == 2)
      handler
        .def("distribute_mg_dofs", &DofLayout::distribute_mg_dofs)
        .def("_mg_generation", &DofLayout::mg_generation)
        .def("n_dofs", [](const DofLayout &layout, std::int64_t level) {
          return layout.native().n_dofs(layout.checked_mg_level(level));
        }, nb::arg("level"));

    module.def("_count_dofs_per_fe_component",
      [](const DofLayout &layout, const bool vector_valued_once,
         const std::vector<unsigned int> &target) {
        const auto &dofs = layout.native();
        check_count_grouping(target, dofs.get_fe().n_components(), "target_component");
        return dealii::DoFTools::count_dofs_per_fe_component(dofs, vector_valued_once, target);
      }, nb::arg("layout"), nb::arg("vector_valued_once"), nb::arg("target_component"));
    module.def("_count_dofs_per_fe_block",
      [](const DofLayout &layout, const std::vector<unsigned int> &target) {
        const auto &dofs = layout.native();
        check_count_grouping(target, dofs.get_fe().n_blocks(), "target_block");
        return dealii::DoFTools::count_dofs_per_fe_block(dofs, target);
      }, nb::arg("layout"), nb::arg("target_block"));
    module.def("_extract_dofs", [](const DofLayout &layout, const std::vector<bool> &mask) {
      const auto &dofs = layout.native();
      const auto &element = dofs.get_fe();
      const auto count = element.n_components();
      if (!mask.empty())
        {
          if (mask.size() != count)
            throw std::invalid_argument("the field mask must contain one entry per component");
          for (unsigned int i = 0; i < element.n_dofs_per_cell(); ++i)
            {
              const auto &components = element.get_nonzero_components(i);
              bool selected = false;
              bool unselected = false;
              for (unsigned int component = 0; component < count; ++component)
                if (components[component])
                  {
                    selected |= mask[component];
                    unselected |= !mask[component];
                  }
              if (selected && unselected)
                throw std::invalid_argument("a field mask cannot split a nonprimitive DoF");
            }
        }
      return dealii::DoFTools::extract_dofs(dofs, dealii::ComponentMask(mask));
    }, nb::arg("layout"), nb::arg("mask"));
    return std::pair{triangulation, handler};
  }
} // namespace py_dealii

#endif
