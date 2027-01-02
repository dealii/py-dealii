#include "discretization/multigrid_transfer.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/shared_ptr.h>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace nb = nanobind;

namespace py_dealii
{
  MGTransferLayout::MGTransferLayout(std::shared_ptr<DofLayout> layout)
    : owner(std::move(layout))
    , active_generation(owner->layout_generation())
    , level_generation(owner->mg_generation())
  {
    owner->checked_mg_level(0);
  }

  const DofLayout &
  MGTransferLayout::checked_owner() const
  {
    if (owner->layout_generation() != active_generation ||
        owner->mg_generation() != level_generation)
      throw std::invalid_argument("multigrid transfer or vectors refer to a stale DoF layout");
    return *owner;
  }

  void
  MGTransferLayout::check_compatible(const MGTransferLayout &other) const
  {
    if (&checked_owner() != &other.checked_owner())
      throw std::invalid_argument("multigrid vectors belong to a different DoF handler");
  }

  MGLevelVectors::MGLevelVectors(const std::shared_ptr<DofLayout> &owner)
    : layout(owner)
    , values(0, layout.checked_owner().native().get_triangulation().n_levels() - 1)
  {
    for (unsigned int level = 0; level <= values.max_level(); ++level)
      values[level].reinit(owner->native().n_dofs(level));
  }

  unsigned int
  MGLevelVectors::level_count() const
  {
    layout.checked_owner();
    return values.n_levels();
  }

  MGSerialVector &
  MGLevelVectors::at(const std::int64_t level)
  {
    return values[layout.checked_owner().checked_mg_level(level)];
  }

  const MGSerialVector &
  MGLevelVectors::at(const std::int64_t level) const
  {
    return values[layout.checked_owner().checked_mg_level(level)];
  }

  dealii::MGLevelObject<MGSerialVector> &
  MGLevelVectors::native(const MGTransferLayout &expected)
  {
    layout.check_compatible(expected);
    return values;
  }

  const dealii::MGLevelObject<MGSerialVector> &
  MGLevelVectors::native(const MGTransferLayout &expected) const
  {
    layout.check_compatible(expected);
    return values;
  }

  MGTransferState::MGTransferState(const std::shared_ptr<DofLayout> &owner,
                                   const dealii::MGConstrainedDoFs &source)
    : layout(owner)
    , constraints(source)
    , transfer(constraints)
  {
    transfer.build(layout.checked_owner().native());
  }

  const MGTransferState::Transfer &
  MGTransferState::native() const
  {
    layout.checked_owner();
    return transfer;
  }

  unsigned int
  MGTransferState::checked_adjacent_level(const std::int64_t level) const
  {
    const auto number = layout.checked_owner().checked_mg_level(level);
    if (number == 0)
      throw std::out_of_range("adjacent-level transfer requires a level above zero");
    return number;
  }

  void
  MGTransferState::prolongate(const std::int64_t to_level, MGLevelVectors &dst,
                              const MGLevelVectors &src) const
  {
    const auto level = checked_adjacent_level(to_level);
    transfer.prolongate(level, dst.native(layout)[level], src.native(layout)[level - 1]);
  }

  void
  MGTransferState::restrict_and_add(const std::int64_t from_level, MGLevelVectors &dst,
                                    const MGLevelVectors &src) const
  {
    const auto level = checked_adjacent_level(from_level);
    transfer.restrict_and_add(level, dst.native(layout)[level - 1], src.native(layout)[level]);
  }

  void
  MGTransferState::copy_to_mg(MGLevelVectors &dst, const MGSerialVector &src) const
  {
    const auto &dofs = layout.checked_owner().native();
    if (src.size() != dofs.n_dofs())
      throw std::invalid_argument("active vector size must match the active DoF count");
    transfer.copy_to_mg(dofs, dst.native(layout), src);
  }

  void
  MGTransferState::copy_from_mg(MGSerialVector &dst, const MGLevelVectors &src) const
  {
    const auto &dofs = layout.checked_owner().native();
    if (dst.size() != dofs.n_dofs())
      throw std::invalid_argument("active vector size must match the active DoF count");
    transfer.copy_from_mg(dofs, dst, src.native(layout));
  }

  namespace
  {
    using Input = nb::ndarray<nb::numpy, const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
    using Output = nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

    void
    write_vector(MGSerialVector &dst, const Input &src)
    {
      if (dst.size() != src.shape(0))
        throw std::invalid_argument("vector size must match the DoF count");
      std::copy_n(src.data(), dst.size(), dst.begin());
    }

    void
    read_vector(const Output &dst, const MGSerialVector &src)
    {
      if (dst.shape(0) != src.size())
        throw std::invalid_argument("vector size must match the DoF count");
      std::copy(src.begin(), src.end(), dst.data());
    }
  }

  void
  register_multigrid_transfer(nb::module_ &module)
  {
    using namespace nb::literals;
    nb::class_<MGLevelVectors>(module, "_MGLevelVectors")
      .def(nb::init<const std::shared_ptr<DofLayout> &>(), "layout"_a)
      .def("level_count", &MGLevelVectors::level_count)
      .def("level_size",
           [](const MGLevelVectors &v, const std::int64_t level) { return v.at(level).size(); })
      .def("read",
           [](const MGLevelVectors &v, const std::int64_t level, const Output &dst) {
             read_vector(dst, v.at(level));
           }, "level"_a, "dst"_a.noconvert())
      .def("write",
           [](MGLevelVectors &v, const std::int64_t level, const Input &src) {
             write_vector(v.at(level), src);
           }, "level"_a, "src"_a.noconvert());

    nb::class_<MGTransferState>(module, "_MGTransferPrebuilt")
      .def("prolongate", &MGTransferState::prolongate, "to_level"_a, "dst"_a, "src"_a)
      .def("restrict_and_add", &MGTransferState::restrict_and_add,
           "from_level"_a, "dst"_a, "src"_a)
      .def("copy_to_mg",
           [](const MGTransferState &t, MGLevelVectors &dst, const Input &src) {
             MGSerialVector values(src.shape(0));
             write_vector(values, src);
             t.copy_to_mg(dst, values);
           }, "dst"_a, "src"_a.noconvert())
      .def("copy_from_mg",
           [](const MGTransferState &t, const Output &dst, const MGLevelVectors &src) {
             MGSerialVector values(dst.shape(0));
             t.copy_from_mg(values, src);
             read_vector(dst, values);
           }, "dst"_a.noconvert(), "src"_a);
  }
}
