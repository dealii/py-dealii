#include "fe_interface_values_bindings.h"
#include "interior_faces.h"
#include "mapping_q_cache.h"
#include "quadrature_rule.h"

#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using namespace dealii;
    using Snapshot = nb::ndarray<nb::numpy, const double, nb::c_contig>;
    using DofIndex = types::global_dof_index;
    using IndexArray = nb::ndarray<nb::numpy, const DofIndex, nb::ndim<1>, nb::c_contig>;
    using OptionalIndex = std::optional<std::int64_t>;
    const auto default_flags = update_values | update_gradients | update_quadrature_points |
                                   update_normal_vectors | update_JxW_values;

    template <class Fill>
    Snapshot
    snapshot(const std::vector<std::size_t> &shape, const Fill &fill)
    {
      const auto size = std::accumulate(shape.begin(), shape.end(), std::size_t{1},
                                        [](const auto lhs, const auto rhs) { return lhs * rhs; });
      auto storage = std::make_unique<double[]>(size);
      fill(storage.get());
      nb::capsule owner(storage.get(), [](void *ptr) noexcept { delete[] static_cast<double *>(ptr); });
      return Snapshot(storage.release(), shape.size(), shape.data(), owner);
    }

    std::optional<unsigned int>
    optional_index(const unsigned int subface)
    {
      return subface == numbers::invalid_unsigned_int ? std::nullopt : std::optional(subface);
    }

    unsigned int
    checked_index(const std::int64_t index)
    {
      if (index < 0 || static_cast<std::uint64_t>(index) >= numbers::invalid_unsigned_int)
        throw std::invalid_argument("local face or subface index is out of range");
      return static_cast<unsigned int>(index);
    }

    template <int dim>
    struct BoundFace
    {
      using Layout = DofLayoutHandle<dim, dim>;
      using Face = InteriorFace<dim>;

      std::shared_ptr<Layout> layout;
      std::uint64_t generation;
      Face face;

      const Face &checked() const
      {
        check_dof_generation(*layout, generation);
        return face;
      }

      DoFCellHandle<dim> cell(const bool plus) const
      {
        const auto &current = checked();
        const auto &side = plus ? current.plus : current.minus;
        return {layout, side.cell, generation};
      }
    };

    template <int dim>
    class FaceCursor
    {
      using Layout = DofLayoutHandle<dim, dim>;

    public:
      FaceCursor(std::shared_ptr<Layout> layout, const std::uint64_t generation)
        : layout(std::move(layout)), generation(generation), cursor(this->layout->native())
      {
        check_dof_generation(*this->layout, generation);
      }

      BoundFace<dim> next()
      {
        check_dof_generation(*layout, generation);
        const auto face = cursor.next();
        if (!face)
          throw nb::stop_iteration();
        return {layout, generation, *face};
      }

    private:
      std::shared_ptr<Layout> layout;
      std::uint64_t generation;
      InteriorFaces<dim> cursor;
    };

    template <int dim>
    struct FaceRange
    {
      std::shared_ptr<DofLayoutHandle<dim, dim>> layout;
      std::uint64_t generation;

      FaceCursor<dim> iterate() const
      {
        return {layout, generation};
      }
    };

    template <int dim>
    class InterfaceEvaluator
    {
      using Layout = DofLayoutHandle<dim, dim>;
      using Mapping = dealii::Mapping<dim>;
      using Cell = DoFCellHandle<dim>;
      using Face = InteriorFace<dim>;

    public:
      InterfaceEvaluator(std::shared_ptr<Layout> layout, std::shared_ptr<Mapping> mapping,
                         const QuadratureRule &rule, const unsigned int flags)
        : layout(std::move(layout))
        , mapping(std::move(mapping))
        , generation(this->layout->layout_generation())
        , flags(static_cast<UpdateFlags>(flags))
      {
        if ((flags & ~static_cast<unsigned int>(default_flags)) != 0)
          throw std::invalid_argument("unsupported FEInterfaceValues update flags");
        this->layout->triangulation()->validate_mapping_compatibility(*this->mapping);
        const auto &element = this->layout->native().get_fe();
        if (element.n_dofs_per_cell() == 0)
          throw std::invalid_argument("FEInterfaceValues requires a finite element with local DoFs");
        const auto quadrature = resolve_face_quadrature(element.reference_cell(), 0, rule);
        // Keep physical points internally even when their public flag is omitted.
        values = std::make_unique<FEInterfaceValues<dim>>(
          *this->mapping, element, quadrature, this->flags | update_quadrature_points);
      }

      void reinit(const BoundFace<dim> &next)
      {
        if (next.layout != layout)
          throw std::invalid_argument("the interface belongs to a different DoF handler");
        reinit_face(next.checked());
      }

      void reinit(const Cell &plus, const std::int64_t plus_face, const OptionalIndex plus_subface,
                  const Cell &minus, const std::int64_t minus_face, const OptionalIndex minus_subface)
      {
        if (plus.dof_handler() != layout || minus.dof_handler() != layout)
          throw std::invalid_argument("the interface cells belong to a different DoF handler");
        const auto &plus_cell = plus.native_dof_cell();
        const auto &minus_cell = minus.native_dof_cell();
        if (!plus_cell->is_active() || !minus_cell->is_active() || plus_cell == minus_cell)
          throw std::invalid_argument("an interface requires two distinct active cells");
        const Face face{
          {typename Face::Cell(plus_cell), checked_index(plus_face),
           plus_subface ? checked_index(*plus_subface) : Face::whole_face},
          {typename Face::Cell(minus_cell), checked_index(minus_face),
           minus_subface ? checked_index(*minus_subface) : Face::whole_face}
        };
        validate_interior_face(face);
        reinit_face(face);
      }

      std::uint64_t revision() const
      {
        check();
        return reinit_generation;
      }

      IndexArray indices() const
      {
        check();
        auto indices = std::make_unique<std::vector<DofIndex>>(values->get_interface_dof_indices());
        const auto count = indices->size();
        const auto data = indices->data();
        nb::capsule owner(indices.get(), [](void *ptr) noexcept {
          delete static_cast<std::vector<DofIndex> *>(ptr);
        });
        indices.release();
        return {data, {count}, owner};
      }

      auto local_indices() const
      {
        check();
        std::vector<std::array<std::optional<unsigned int>, 2>> result;
        result.reserve(values->n_current_interface_dofs());
        for (const auto i : values->dof_indices())
          {
            const auto local = values->interface_dof_to_dof_indices(i);
            result.push_back({optional_index(local[0]), optional_index(local[1])});
          }
        return result;
      }

      Cell cell(const bool plus, const std::uint64_t revision) const
      {
        check_side(revision);
        return {layout, plus ? current->plus.cell : current->minus.cell, generation};
      }

      Snapshot points(const bool plus, const std::uint64_t revision) const
      {
        const auto &view = checked_view(plus, revision, update_quadrature_points);
        return snapshot({view.n_quadrature_points, dim}, [&](double *out) {
          for (const auto q : view.quadrature_point_indices())
            for (unsigned int axis = 0; axis < dim; ++axis)
              *out++ = view.quadrature_point(side_point(plus, q))[axis];
        });
      }

      Snapshot normal_vectors(const bool plus, const std::uint64_t revision) const
      {
        const auto &view = checked_view(plus, revision, update_normal_vectors);
        return snapshot({view.n_quadrature_points, dim}, [&](double *out) {
          for (const auto q : view.quadrature_point_indices())
            for (unsigned int axis = 0; axis < dim; ++axis)
              *out++ = view.normal_vector(side_point(plus, q))[axis];
        });
      }

      Snapshot weights(const bool plus, const std::uint64_t revision) const
      {
        const auto &view = checked_view(plus, revision, update_JxW_values);
        return snapshot({view.n_quadrature_points}, [&](double *out) {
          for (const auto q : view.quadrature_point_indices())
            *out++ = view.JxW(side_point(plus, q));
        });
      }

      Snapshot shapes(const bool plus, const std::uint64_t revision) const
      {
        return side_basis<false>(plus, revision);
      }

      Snapshot gradients(const bool plus, const std::uint64_t revision) const
      {
        return side_basis<true>(plus, revision);
      }

      template <bool derivative>
      Snapshot joint_basis(const double plus_weight, const double minus_weight) const
      {
        check();
        require_flag(derivative ? update_gradients : update_values);
        const auto &plus = values->get_fe_face_values(0);
        const auto &minus = values->get_fe_face_values(1);
        const auto components = plus.get_fe().n_components();
        const auto shape = basis_shape<derivative>(plus.n_quadrature_points,
                                                  values->n_current_interface_dofs(), components);
        return snapshot(shape, [&](double *out) {
          for (const auto q : plus.quadrature_point_indices())
            for (const auto i : values->dof_indices())
              {
                const auto [local_plus, local_minus] = values->interface_dof_to_dof_indices(i);
                for (unsigned int component = 0; component < components; ++component)
                  {
                    using Sample = std::conditional_t<derivative, Tensor<1, dim>, double>;
                    Sample sample{};
                    if (local_plus != numbers::invalid_unsigned_int)
                      sample += plus_weight * basis_sample<derivative>(plus, local_plus, q, component);
                    if (local_minus != numbers::invalid_unsigned_int)
                      sample += minus_weight * basis_sample<derivative>(minus, local_minus,
                                                                      minus_points[q], component);
                    store_sample<derivative>(out, sample);
                  }
              }
        });
      }

    private:
      template <bool derivative>
      static auto basis_shape(const unsigned int points, const unsigned int dofs,
                              const unsigned int components)
      {
        std::vector<std::size_t> shape{points, dofs};
        if (components > 1)
          shape.push_back(components);
        if constexpr (derivative)
          shape.push_back(dim);
        return shape;
      }

      template <bool derivative>
      static auto basis_sample(const FEValuesBase<dim> &view, const unsigned int i,
                               const unsigned int q, const unsigned int component)
      {
        if constexpr (derivative)
          return view.shape_grad_component(i, q, component);
        else
          return view.shape_value_component(i, q, component);
      }

      template <bool derivative, class Sample>
      static void store_sample(double *&out, const Sample &sample)
      {
        if constexpr (derivative)
          for (unsigned int axis = 0; axis < dim; ++axis)
            *out++ = sample[axis];
        else
          *out++ = sample;
      }

      template <bool derivative>
      Snapshot side_basis(const bool plus, const std::uint64_t revision) const
      {
        const auto &view = checked_view(plus, revision, derivative ? update_gradients : update_values);
        const auto components = view.get_fe().n_components();
        const auto shape = basis_shape<derivative>(view.n_quadrature_points, view.dofs_per_cell, components);
        return snapshot(shape, [&](double *out) {
          for (const auto q : view.quadrature_point_indices())
            for (const auto i : view.dof_indices())
              for (unsigned int component = 0; component < components; ++component)
                store_sample<derivative>(out, basis_sample<derivative>(view, i, side_point(plus, q), component));
        });
      }

      void reinit_face(const Face &face)
      {
        check_dof_generation(*layout, generation);
        const auto next_revision = cache_revision();
        current.reset();
        ++reinit_generation;
        reinit_interface(*values, face);
        minus_points = align_interface_points(*values, face);
        current = face;
        mapping_revision = next_revision;
      }

      std::optional<std::uint64_t> cache_revision() const
      {
        if constexpr (dim == 2)
          if (const auto *cache = dynamic_cast<const CheckedMappingQCache *>(mapping.get()))
            return cache->checked_revision(*layout->triangulation());
        return std::nullopt;
      }

      void check() const
      {
        if (!current)
          throw std::runtime_error("call FEInterfaceValues.reinit before accessing interface data");
        check_dof_generation(*layout, generation);
        if (cache_revision() != mapping_revision)
          throw std::invalid_argument("reinit FEInterfaceValues after refreshing MappingQCache");
      }

      void check_side(const std::uint64_t revision) const
      {
        check();
        if (revision != reinit_generation)
          throw std::invalid_argument("the interface side view is stale after reinit");
      }

      void require_flag(const UpdateFlags required) const
      {
        if ((flags & required) != required)
          throw std::runtime_error("the requested FEInterfaceValues quantity requires its update flag");
      }

      const FEFaceValuesBase<dim> &
      checked_view(const bool plus, const std::uint64_t revision, const UpdateFlags required) const
      {
        check_side(revision);
        require_flag(required);
        return values->get_fe_face_values(plus ? 0 : 1);
      }

      unsigned int side_point(const bool plus, const unsigned int q) const
      {
        return plus ? q : minus_points[q];
      }

      std::shared_ptr<Layout> layout;
      std::shared_ptr<Mapping> mapping;
      std::uint64_t generation;
      UpdateFlags flags;
      std::unique_ptr<FEInterfaceValues<dim>> values;
      std::optional<Face> current;
      std::optional<std::uint64_t> mapping_revision;
      std::uint64_t reinit_generation = 0;
      std::vector<unsigned int> minus_points;
    };
  } // namespace

  template <int dim>
  void
  register_fe_interface_values(nb::module_ &module,
                               nb::class_<DofLayoutHandle<dim, dim>> &dof_handler)
  {
    using Layout = DofLayoutHandle<dim, dim>;
    using Descriptor = BoundFace<dim>;
    using Evaluator = InterfaceEvaluator<dim>;
    using Cell = DoFCellHandle<dim>;
    using namespace nb::literals;

    module.attr("_fe_interface_values_default_flags") = static_cast<unsigned int>(default_flags);

    nb::class_<Descriptor>(module, "InteriorFace",
                           "A physical interior face with checked plus and minus side descriptors.")
      .def_prop_ro("plus_cell", [](const Descriptor &face) { return face.cell(true); })
      .def_prop_ro("minus_cell", [](const Descriptor &face) { return face.cell(false); })
      .def_prop_ro("plus_face", [](const Descriptor &face) { return face.checked().plus.face; })
      .def_prop_ro("minus_face", [](const Descriptor &face) { return face.checked().minus.face; })
      .def_prop_ro("plus_subface", [](const Descriptor &face) {
        return optional_index(face.checked().plus.subface);
      })
      .def_prop_ro("minus_subface", [](const Descriptor &face) {
        return optional_index(face.checked().minus.subface);
      });

    nb::class_<FaceCursor<dim>>(module, "_InteriorFaceIterator")
      .def("__iter__", [](FaceCursor<dim> &cursor) -> FaceCursor<dim> & { return cursor; },
           nb::rv_policy::reference_internal)
      .def("__next__", &FaceCursor<dim>::next);
    nb::class_<FaceRange<dim>>(module, "_InteriorFaces")
      .def("__iter__", &FaceRange<dim>::iterate);
    dof_handler.def("interior_faces", [](const std::shared_ptr<Layout> &layout) {
      layout->native();
      return FaceRange<dim>{layout, layout->layout_generation()};
    });

    nb::class_<Evaluator>(module, "_FEInterfaceValues")
      .def(nb::init<std::shared_ptr<Layout>, std::shared_ptr<Mapping<dim>>,
                    const QuadratureRule &, unsigned int>())
      .def("reinit", nb::overload_cast<const Descriptor &>(&Evaluator::reinit), "interface"_a)
      .def("reinit", nb::overload_cast<const Cell &, std::int64_t, OptionalIndex,
                                     const Cell &, std::int64_t, OptionalIndex>(&Evaluator::reinit),
           "cell"_a, "face"_a, "subface"_a.none(), "neighbor"_a, "neighbor_face"_a,
           "neighbor_subface"_a.none())
      .def_prop_ro("revision", &Evaluator::revision)
      .def_prop_ro("indices", &Evaluator::indices, nb::rv_policy::reference)
      .def_prop_ro("local_indices", &Evaluator::local_indices)
      .def("cell", &Evaluator::cell)
      .def("points", &Evaluator::points)
      .def("normals", &Evaluator::normal_vectors)
      .def("weights", &Evaluator::weights)
      .def("shapes", &Evaluator::shapes)
      .def("gradients", &Evaluator::gradients)
      .def("joint_shapes", &Evaluator::template joint_basis<false>)
      .def("joint_gradients", &Evaluator::template joint_basis<true>);
  }

  template void register_fe_interface_values<2>(nb::module_ &, nb::class_<DofLayoutHandle<2, 2>> &);
  template void register_fe_interface_values<3>(nb::module_ &, nb::class_<DofLayoutHandle<3, 3>> &);
} // namespace py_dealii
