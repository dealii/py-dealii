#pragma once

#include "discretization/native_types.h"

#include <deal.II/base/mg_level_object.h>
#include <deal.II/lac/vector.h>
#include <deal.II/multigrid/mg_constrained_dofs.h>
#include <deal.II/multigrid/mg_transfer.h>

namespace nanobind { class module_; }

namespace py_dealii
{
  using MGSerialVector = dealii::Vector<double>;

  // The vector storage and transfer share the same active and MG generations.
  class MGTransferLayout
  {
  public:
    explicit MGTransferLayout(std::shared_ptr<DofLayout>);
    const DofLayout &checked_owner() const;
    void check_compatible(const MGTransferLayout &) const;

  private:
    std::shared_ptr<DofLayout> owner;
    std::uint64_t active_generation;
    std::uint64_t level_generation;
  };

  class MGLevelVectors
  {
  public:
    explicit MGLevelVectors(const std::shared_ptr<DofLayout> &);
    unsigned int level_count() const;
    MGSerialVector &at(std::int64_t);
    const MGSerialVector &at(std::int64_t) const;
    dealii::MGLevelObject<MGSerialVector> &native(const MGTransferLayout &);
    const dealii::MGLevelObject<MGSerialVector> &native(const MGTransferLayout &) const;

  private:
    MGTransferLayout layout;
    dealii::MGLevelObject<MGSerialVector> values;
  };

  class MGTransferState
  {
  public:
    using Transfer = dealii::MGTransferPrebuilt<MGSerialVector>;

    MGTransferState(const std::shared_ptr<DofLayout> &, const dealii::MGConstrainedDoFs &);
    const Transfer &native() const;
    void prolongate(std::int64_t, MGLevelVectors &, const MGLevelVectors &) const;
    void restrict_and_add(std::int64_t, MGLevelVectors &, const MGLevelVectors &) const;
    void copy_to_mg(MGLevelVectors &, const MGSerialVector &) const;
    void copy_from_mg(MGSerialVector &, const MGLevelVectors &) const;

  private:
    unsigned int checked_adjacent_level(std::int64_t) const;

    MGTransferLayout layout;
    // Transfer observes this snapshot. Keep it alive until after Transfer.
    dealii::MGConstrainedDoFs constraints;
    Transfer transfer;
  };

  void register_multigrid_transfer(nanobind::module_ &);
}
