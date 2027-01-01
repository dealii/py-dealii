#include "fe_values_bindings.h"
#include "dof_cells.h"
#include "finite_element_system.h"
#include "mapping_q_cache.h"
#include "quadrature_rule.h"

#include <deal.II/fe/fe_nothing.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>

#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using namespace dealii;
    using Array = nb::ndarray<nb::numpy, const double, nb::c_contig>;
    using LocalValues = nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig>;

    const auto default_flags =
      update_values | update_gradients | update_quadrature_points | update_JxW_values;
    const auto face_default_flags = default_flags | update_normal_vectors;

    UpdateFlags
    checked_flags(const unsigned int flags, const UpdateFlags defaults)
    {
      const auto allowed_flags = static_cast<unsigned int>(defaults | update_hessians);
      if ((flags & ~allowed_flags) != 0)
        throw std::invalid_argument("unsupported FEValues update flags");
      return static_cast<UpdateFlags>(flags);
    }

    template <class Fill>
    Array
    snapshot(const std::vector<std::size_t> &shape, const Fill &fill)
    {
      const auto size = std::accumulate(
        shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>{});
      auto storage = std::make_unique<double[]>(size);
      fill(storage.get());
      const nb::capsule owner(storage.get(), [](void *ptr) noexcept {
        delete[] static_cast<double *>(ptr);
      });
      const auto data = storage.release();
      return Array(data, shape.size(), shape.data(), owner);
    }

    void
    write(double *&out, const double value)
    {
      *out++ = value;
    }

    template <int rank, int dim>
    void
    write(double *&out, const Tensor<rank, dim> &tensor)
    {
      for (unsigned int d = 0; d < dim; ++d)
        write(out, tensor[d]);
    }

    template <int dim, class Evaluator>
    class Values
    {
      static constexpr bool volume = std::is_same_v<Evaluator, dealii::FEValues<dim>>;
      static constexpr bool subface = std::is_same_v<Evaluator, dealii::FESubfaceValues<dim>>;
      using Entity = ReferenceCell<Evaluator::integral_dimension>;
      using Mapping = dealii::Mapping<dim>;
      using Element = dealii::FiniteElement<dim>;
      using DofLayout = DofLayoutHandle<dim, dim>;
      using NativeValues = FEValuesBase<dim>;
      using TriangulationCell = TriangulationCellHandle<dim>;
      using DoFCell = DoFCellHandle<dim>;

      template <auto getter, UpdateFlags flag>
      auto
      shape_at(const std::int64_t i, const std::int64_t q,
               const std::optional<std::int64_t> component) const
      {
        check_field_access(flag);
        if (vector && !component)
          throw std::invalid_argument("vector shape access requires a component index");
        return (values.get()->*getter)(checked_index(i, element->n_dofs_per_cell()),
                                      checked_index(q, values->n_quadrature_points),
                                      checked_index(component.value_or(0), element->n_components()));
      }

    public:
      Values(std::shared_ptr<Mapping> mapping,
             std::shared_ptr<Element> element,
             const QuadratureRule &quadrature,
             const unsigned int requested_flags,
             std::shared_ptr<DofLayout> layout,
             std::optional<bool> vector)
        : mapping(std::move(mapping))
        , element(std::move(element))
        , layout(std::move(layout))
        , layout_generation(this->layout ? this->layout->layout_generation() : 0)
        , rule(quadrature)
        , flags(checked_flags(requested_flags, volume ? default_flags : face_default_flags))
        , vector(vector.value_or(this->element->n_components() > 1 ||
                                 dynamic_cast<const FESystem<dim> *>(this->element.get()) != nullptr))
      {
        if (const auto *system = dynamic_cast<const FESystem<dim> *>(this->element.get());
            system && is_mixed_system(*system))
          throw std::invalid_argument("FEValues does not support mixed FESystem elements");
        if (this->layout && this->layout->finite_element() != this->element)
          throw std::invalid_argument("the finite element does not match the DoF layout");
        if (!this->vector && this->element->n_components() != 1)
          throw std::invalid_argument("a scalar evaluator requires a single-component element");
        if constexpr (dim == 2)
          if (const auto *cache = dynamic_cast<const CheckedMappingQCache *>(this->mapping.get()))
            cache->validate_initialized();
        if (!this->mapping->is_compatible_with(this->element->reference_cell()))
          throw std::invalid_argument("the mapping does not match the element reference cell");
      }

      void
      reinit(std::shared_ptr<TriangulationCell> next,
             const std::int64_t face_no = 0, const std::int64_t subface_no = 0)
      {
        check_layout();
        const auto next_mapping_revision = cache_revision_for(*next);
        const auto &geometry = next->native();
        const DoFLevelCell *level_cell = nullptr;
        if constexpr (dim == 2)
          level_cell = dynamic_cast<const DoFLevelCell *>(next.get());
        const bool geometry_only =
          level_cell && dynamic_cast<const FE_Nothing<dim> *>(element.get()) != nullptr;
        if (level_cell && !volume)
          throw std::invalid_argument("Multigrid level cells require volume FEValues");
        if (!geometry->is_active() && !level_cell)
          throw std::invalid_argument("FEValues requires an active cell");
        const auto reference_cell = geometry->reference_cell();
        if (reference_cell != element->reference_cell())
          throw std::invalid_argument("the cell does not match the element reference cell");
        if (layout && &geometry->get_triangulation() != &layout->triangulation()->native())
          throw std::invalid_argument("the cell belongs to a different triangulation");

        const auto *dof_cell = dynamic_cast<const DoFCell *>(next.get());
        if (dof_cell)
          {
            const auto &handler = dof_cell->dof_handler();
            if (layout && handler != layout)
              throw std::invalid_argument("the cell belongs to a different DoF handler");
            if (element != handler->finite_element())
              throw std::invalid_argument("the finite element does not match the DoF cell");
          }

        if (level_cell)
          {
            if constexpr (dim == 2)
              {
                const auto &handler = level_cell->dof_handler();
                if (layout && handler != layout)
                  throw std::invalid_argument("the level cell belongs to a different DoF handler");
                if (!geometry_only && element != handler->finite_element())
                  throw std::invalid_argument("the finite element does not match the level cell");
              }
          }

        unsigned int face = 0;
        unsigned int child = 0;
        if constexpr (!volume)
          face = checked_index(face_no, geometry->n_faces(), "face index out of range");
        if constexpr (subface)
          child = checked_subface(geometry, face, subface_no);

        const Entity entity = [&] {
          if constexpr (volume)
            return reference_cell;
          else
            return reference_cell.face_reference_cell(face);
        }();
        if (!values || entity != resolved_entity || next_mapping_revision != mapping_revision)
          {
            values = std::make_unique<Evaluator>(
              *mapping, *element, resolve_quadrature(entity, rule), flags);
            resolved_entity = entity;
          }

        const auto reinit_native = [&](const auto &iterator) {
          if constexpr (volume)
            values->reinit(iterator);
          else if constexpr (subface)
            values->reinit(iterator, face, child);
          else
            values->reinit(iterator, face);
        };
        ++reinit_generation;
        try
          {
            // Hold both cell owners while deal.II disconnects from the previous mesh.
            if (dof_cell)
              reinit_native(dof_cell->native_dof_cell());
            else if constexpr (dim == 2 && volume)
              {
                if (level_cell && !geometry_only)
                  reinit_native(level_cell->native_level_cell());
                else
                  reinit_native(geometry);
              }
            else
              reinit_native(geometry);
          }
        catch (...)
          {
            values.reset();
            cell.reset();
            throw;
          }
        cell = std::move(next);
        mapping_revision = next_mapping_revision;
        geometry_revision = cell->triangulation()->geometry_generation();
      }

      std::size_t
      n_quadrature_points() const
      {
        check_access();
        return values->n_quadrature_points;
      }

      std::size_t
      n_local_dofs() const
      {
        check_access();
        return element->n_dofs_per_cell();
      }

      std::array<double, dim>
      quadrature_point(const std::int64_t q) const
      {
        check_access(update_quadrature_points);
        const auto &point = values->quadrature_point(checked_index(q, values->n_quadrature_points));
        std::array<double, dim> result;
        for (unsigned int axis = 0; axis < dim; ++axis)
          result[axis] = point[axis];
        return result;
      }

      Array
      quadrature_points() const
      {
        check_access(update_quadrature_points);
        return snapshot({values->n_quadrature_points, dim}, [&](double *out) {
          for (const auto &point : values->get_quadrature_points())
            for (unsigned int axis = 0; axis < dim; ++axis)
              write(out, point[axis]);
        });
      }

      nb::object
      evaluate(const nb::object &expression) const
      {
        check_access();
        const auto mesh = cell->triangulation();
        const auto generation = reinit_generation;
        const auto check_evaluation = [&] {
          check_access();
          if (generation != reinit_generation)
            throw std::runtime_error("FEValues was reinitialized during expression evaluation");
        };
        const auto bound = nb::module_::import_("dealii.binding.expressions")
                             .attr("bind_geometry_expression")(
                               expression, nb::cast(mesh), !volume);
        const bool needs_points = nb::cast<bool>(bound.attr("requires_points"));
        const bool needs_normals = nb::cast<bool>(bound.attr("requires_normals"));
        // Python binding and JIT execution can release the GIL.
        check_evaluation();
        if (needs_points && (flags & update_quadrature_points) == 0)
          throw std::runtime_error("FEValues.evaluate requires the update_quadrature_points flag");
        if (needs_normals && (flags & update_normal_vectors) == 0)
          throw std::runtime_error("FEFaceValues.evaluate requires the update_normal_vectors flag");
        const auto size = values->n_quadrature_points;
        const auto points = needs_points ? quadrature_points() : Array{};
        const auto normals = needs_normals ? normal_vectors() : Array{};
        auto result = bound.attr("sample")(
          size, needs_points ? nb::cast(points, nb::rv_policy::reference) : nb::none(),
          needs_normals ? nb::cast(normals, nb::rv_policy::reference) : nb::none());
        check_evaluation();
        return result;
      }

      Array
      JxW() const
      {
        check_access(update_JxW_values);
        return snapshot({values->n_quadrature_points}, [&](double *out) {
          const auto &weights = values->get_JxW_values();
          std::copy(weights.begin(), weights.end(), out);
        });
      }

      Array
      normal_vectors() const
      {
        check_access(update_normal_vectors);
        return snapshot({values->n_quadrature_points, dim}, [&](double *out) {
          for (const auto &normal : values->get_normal_vectors())
            write(out, normal);
        });
      }

      double
      shape_value(const std::int64_t i, const std::int64_t q,
                  const std::optional<std::int64_t> component) const
      {
        return shape_at<&NativeValues::shape_value_component, update_values>(i, q, component);
      }

      std::array<double, dim>
      shape_grad(const std::int64_t i, const std::int64_t q,
                 const std::optional<std::int64_t> component) const
      {
        const auto grad =
          shape_at<&NativeValues::shape_grad_component, update_gradients>(i, q, component);
        std::array<double, dim> result;
        for (unsigned int axis = 0; axis < dim; ++axis)
          result[axis] = grad[axis];
        return result;
      }

      double
      shape_divergence(const std::int64_t i, const std::int64_t q) const
      {
        check_divergence_access();
        return (*values)[FEValuesExtractors::Vector(0)].divergence(
          checked_index(i, element->n_dofs_per_cell()),
          checked_index(q, values->n_quadrature_points));
      }

      Array
      shape_divergences() const
      {
        check_divergence_access();
        const auto &view = (*values)[FEValuesExtractors::Vector(0)];
        return snapshot({values->n_quadrature_points, element->n_dofs_per_cell()}, [&](double *out) {
          for (const auto q : values->quadrature_point_indices())
            for (const auto i : values->dof_indices())
              write(out, view.divergence(i, q));
        });
      }

      Array
      get_function_divergences(const nb::object &u) const
      {
        check_divergence_access();
        const auto coefficients = local_values(u, update_gradients);
        const ArrayView<double> local(coefficients.data(), coefficients.shape(0));
        const auto &view = (*values)[FEValuesExtractors::Vector(0)];
        return snapshot({values->n_quadrature_points}, [&](double *out) {
          std::vector<double> samples(values->n_quadrature_points);
          view.get_function_divergences_from_local_dof_values(local, samples);
          std::copy(samples.begin(), samples.end(), out);
        });
      }

      template <auto getter, UpdateFlags flag, unsigned int rank>
      Array
      shapes() const
      {
        check_field_access(flag);
        std::vector<std::size_t> shape{values->n_quadrature_points, element->n_dofs_per_cell()};
        append_axes(shape, rank);
        return snapshot(shape, [&](double *out) {
          for (const auto q : values->quadrature_point_indices())
            for (const auto i : values->dof_indices())
              for (unsigned int c = 0; c < element->n_components(); ++c)
                write(out, (values.get()->*getter)(i, q, c));
        });
      }

      template <UpdateFlags flag, class Sample>
      Array
      sample(const nb::object &u) const
      {
        const auto coefficients = local_values(u, flag);
        const auto n_points = values->n_quadrature_points;
        const auto n_components = element->n_components();
        constexpr bool gradients = flag == update_gradients;
        constexpr unsigned int rank = gradients ? 1 : 0;
        std::vector<std::size_t> shape{n_points};
        append_axes(shape, rank);
        const ArrayView<double> local(coefficients.data(), coefficients.shape(0));
        return snapshot(shape, [&](double *out) {
          std::vector<Sample> samples(n_points);
          for (unsigned int c = 0; c < n_components; ++c)
            {
              const auto &view = (*values)[FEValuesExtractors::Scalar(c)];
              if constexpr (gradients)
                view.get_function_gradients_from_local_dof_values(local, samples);
              else
                view.get_function_values_from_local_dof_values(local, samples);
              for (const auto q : values->quadrature_point_indices())
                {
                  auto *entry = out + (q * n_components + c) * (gradients ? dim : 1);
                  write(entry, samples[q]);
                }
            }
        });
      }

    private:
      LocalValues
      local_values(const nb::object &u, const UpdateFlags flag) const
      {
        check_field_access(flag);
        if constexpr (dim == 2)
          if (dynamic_cast<const DoFLevelCell *>(cell.get()))
            throw std::invalid_argument("An active Function cannot be sampled on a multigrid level cell");
        const auto bound = std::dynamic_pointer_cast<DoFCell>(cell);
        if (!bound)
          throw std::invalid_argument("field evaluation requires a DoFCell");

        const auto local_values = nb::cast(bound).attr("get_dof_values")(u);
        LocalValues coefficients;
        if (!nb::try_cast(local_values, coefficients, false))
          throw nb::type_error("FEValues currently supports only float64 fields");
        check_access(flag);
        if (bound != cell || coefficients.shape(0) != element->n_dofs_per_cell())
          throw std::invalid_argument("the field coefficients do not match the bound cell");
        return coefficients;
      }

      void
      check_divergence_access() const
      {
        check_field_access(update_gradients);
        if (!vector || element->n_components() != dim)
          throw std::invalid_argument("divergence requires a vector with one component per physical dimension");
      }

      void
      check_field_access(const UpdateFlags required) const
      {
        if (element->n_dofs_per_cell() == 0)
          throw std::invalid_argument("FE_Nothing has no basis functions or field values");
        check_access(required);
      }

      void
      check_layout() const
      {
        if (layout)
          check_dof_generation(*layout, layout_generation);
      }

      std::optional<std::uint64_t>
      cache_revision_for(const TriangulationCell &current) const
      {
        if constexpr (dim == 2)
          if (const auto *cache = dynamic_cast<const CheckedMappingQCache *>(mapping.get()))
            return cache->checked_revision(*current.triangulation());
        return std::nullopt;
      }

      void
      check_access(const UpdateFlags required = update_default) const
      {
        if (!cell)
          throw std::runtime_error("call FEValues.reinit before accessing cell data");
        check_layout();
        if (cache_revision_for(*cell) != mapping_revision)
          throw std::invalid_argument("reinit FEValues after refreshing MappingQCache");
        cell->native();
        if (geometry_revision != cell->triangulation()->geometry_generation())
          throw std::invalid_argument("reinit FEValues after changing mesh geometry");
        if ((flags & required) != required)
          throw std::runtime_error("the requested FEValues quantity requires its update flag");
      }

      static unsigned int
      checked_index(const std::int64_t index, const unsigned int size,
                    const char *description = "FEValues index is out of range")
      {
        if (index < 0 || static_cast<std::uint64_t>(index) >= size)
          throw std::out_of_range(description);
        return static_cast<unsigned int>(index);
      }

      void
      append_axes(std::vector<std::size_t> &shape, const unsigned int rank) const
      {
        if (vector)
          shape.push_back(element->n_components());
        shape.insert(shape.end(), rank, dim);
      }

      std::shared_ptr<Mapping> mapping;
      std::shared_ptr<Element> element;
      std::shared_ptr<DofLayout> layout;
      std::uint64_t layout_generation;
      std::uint64_t reinit_generation = 0;
      std::optional<std::uint64_t> mapping_revision;
      std::uint64_t geometry_revision = 0;
      const QuadratureRule rule;
      UpdateFlags flags;
      bool vector;
      Entity resolved_entity;
      std::shared_ptr<TriangulationCell> cell;
      std::unique_ptr<Evaluator> values;
    };
    template <int dim, class Evaluator>
    void
    bind_evaluator(nb::module_ &module, const char *name)
    {
      using namespace nb::literals;
      using Bound = Values<dim, Evaluator>;
      using Mapping = dealii::Mapping<dim>;
      using Element = dealii::FiniteElement<dim>;
      using DofLayout = DofLayoutHandle<dim, dim>;
      using NativeValues = FEValuesBase<dim>;
      using TriangulationCell = TriangulationCellHandle<dim>;
      nb::class_<Bound> cls(module, name);
      cls.def(nb::init<std::shared_ptr<Mapping>, std::shared_ptr<Element>, const QuadratureRule &,
                       unsigned int,
                       std::shared_ptr<DofLayout>, std::optional<bool>>(),
              "mapping"_a, "element"_a, "quadrature"_a, "flags"_a, "layout"_a.none(), "vector"_a.none())
        .def("quadrature_point_indices", [](const Bound &fe) {
          return nb::module_::import_("builtins").attr("range")(fe.n_quadrature_points());
        })
        .def("dof_indices", [](const Bound &fe) {
          return nb::module_::import_("builtins").attr("range")(fe.n_local_dofs());
        })
        .def("quadrature_point", &Bound::quadrature_point, "q"_a)
        .def("shape_value", &Bound::shape_value, "i"_a, "q"_a, "component"_a = nb::none())
        .def("shape_grad", &Bound::shape_grad, "i"_a, "q"_a, "component"_a = nb::none())
        .def("shape_divergence", &Bound::shape_divergence, "i"_a, "q"_a,
             "Evaluate the physical divergence of one vector shape.")
        .def_prop_ro("quadrature_points", &Bound::quadrature_points, nb::rv_policy::reference)
        .def_prop_ro("JxW", &Bound::JxW, nb::rv_policy::reference)
        .def_prop_ro("shape_values", &Bound::template shapes<&NativeValues::shape_value_component,
                                                        update_values, 0>, nb::rv_policy::reference)
        .def_prop_ro("shape_gradients", &Bound::template shapes<&NativeValues::shape_grad_component,
                                                           update_gradients, 1>,
                     nb::rv_policy::reference)
        .def_prop_ro("shape_divergences", &Bound::shape_divergences, nb::rv_policy::reference)
        .def_prop_ro("shape_hessians", &Bound::template shapes<&NativeValues::shape_hessian_component,
                                                          update_hessians, 2>,
                     nb::rv_policy::reference)
        .def("get_function_values", &Bound::template sample<update_values, double>, "u"_a,
             nb::rv_policy::reference)
        .def("get_function_gradients", &Bound::template sample<update_gradients, Tensor<1, dim>>, "u"_a,
             nb::rv_policy::reference)
        .def("get_function_divergences", &Bound::get_function_divergences, "u"_a,
             "Evaluate the physical divergence of a vector field on the bound cell.",
             nb::rv_policy::reference);
      if constexpr (std::is_same_v<Evaluator, dealii::FEValues<dim>>)
        cls.def("reinit", [](Bound &self, std::shared_ptr<TriangulationCell> cell) {
          self.reinit(std::move(cell));
        }, "cell"_a)
          .def("evaluate", &Bound::evaluate, "expression"_a,
               "Sample a real scalar coordinate UFL expression at the current quadrature points.");
      else
        {
          cls.def_prop_ro("normal_vectors", &Bound::normal_vectors, nb::rv_policy::reference);
          if constexpr (std::is_same_v<Evaluator, dealii::FESubfaceValues<dim>>)
            cls.def("reinit", &Bound::reinit, "cell"_a, "face_no"_a, "subface_no"_a);
          else
            cls.def("reinit", [](Bound &self, std::shared_ptr<TriangulationCell> cell,
                                const std::int64_t face_no) {
              self.reinit(std::move(cell), face_no);
            }, "cell"_a, "face_no"_a)
              .def("evaluate", &Bound::evaluate, "expression"_a,
                   "Sample a real scalar UFL expression of the current face points and normals.");
        }
    }
  } // namespace

  template <int dim>
  void
  register_fe_values(nb::module_ &module)
  {
    using namespace dealii;
    module.attr("update_values") = nb::int_(static_cast<unsigned int>(update_values));
    module.attr("update_gradients") = nb::int_(static_cast<unsigned int>(update_gradients));
    module.attr("update_quadrature_points") =
      nb::int_(static_cast<unsigned int>(update_quadrature_points));
    module.attr("update_JxW_values") = nb::int_(static_cast<unsigned int>(update_JxW_values));
    module.attr("update_hessians") = nb::int_(static_cast<unsigned int>(update_hessians));
    module.attr("_fe_values_default_flags") = nb::int_(static_cast<unsigned int>(default_flags));

    bind_evaluator<dim, dealii::FEValues<dim>>(module, "_FEValues");
    if constexpr (dim == 2)
      {
        module.attr("update_normal_vectors") =
          nb::int_(static_cast<unsigned int>(update_normal_vectors));
        module.attr("_fe_face_values_default_flags") =
          nb::int_(static_cast<unsigned int>(face_default_flags));
        bind_evaluator<2, dealii::FEFaceValues<2>>(module, "_FEFaceValues");
        bind_evaluator<2, dealii::FESubfaceValues<2>>(module, "_FESubfaceValues");
      }
  }

  template void register_fe_values<2>(nb::module_ &);
  template void register_fe_values<3>(nb::module_ &);
} // namespace py_dealii
