#ifndef PY_DEALII_BLOCK_SSOR_H
#define PY_DEALII_BLOCK_SSOR_H

#include <deal.II/lac/precondition_block.h>
#include <deal.II/lac/sparse_matrix.h>

#include <functional>
#include <memory>
#include <vector>

namespace py_dealii::linear
{
  using BlockSSORMatrix = dealii::SparseMatrix<double>;
  using NativeBlockSSOR = dealii::PreconditionBlockSSOR<BlockSSORMatrix>;
  using BlockSSORData = NativeBlockSSOR::AdditionalData;
  using BlockSSORInversion = dealii::PreconditionBlockBase<double>::Inversion;

  class BlockSSORSetup
  {
  public:
    BlockSSORSetup(std::shared_ptr<const BlockSSORMatrix> matrix,
                   std::function<void()> validate_layout,
                   const BlockSSORData &data);

    const BlockSSORData &settings() const { return data; }
    const NativeBlockSSOR &prepare(const BlockSSORMatrix &matrix);
    std::vector<double> apply(const std::vector<double> &source);

  private:
    std::shared_ptr<const BlockSSORMatrix> owner;
    std::function<void()> validate_layout;
    BlockSSORData data;
    std::vector<double> diagonal;
    // The preconditioner observes padded_matrix, which observes its pattern.
    std::unique_ptr<dealii::SparsityPattern> padded_pattern;
    std::unique_ptr<BlockSSORMatrix> padded_matrix;
    NativeBlockSSOR preconditioner;
    bool inverted;
  };
}

#endif
