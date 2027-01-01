#ifndef PY_DEALII_SERIAL_BLOCK_H
#define PY_DEALII_SERIAL_BLOCK_H

#include <deal.II/lac/block_sparse_matrix.h>
#include <deal.II/lac/block_sparsity_pattern.h>
#include <deal.II/lac/block_vector.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace py_dealii::linear
{
  using BlockIndex = dealii::types::global_dof_index;
  using BlockSizes = std::vector<BlockIndex>;

  void validate_block_sizes(const BlockSizes &sizes);

  class BlockVectorHandle
  {
  public:
    explicit BlockVectorHandle(const BlockSizes &sizes);

    void reinit(const BlockSizes &sizes);

    const dealii::BlockVector<double> &native() const;
    dealii::BlockVector<double> &native();
    const BlockSizes &block_sizes() const;
    std::uint64_t layout_generation() const;
    void validate_generation(std::uint64_t expected) const;

  private:
    BlockSizes sizes;
    std::unique_ptr<dealii::BlockVector<double>> data;
    std::uint64_t generation = 0;
  };

  class BlockSparseMatrixHandle
  {
  public:
    explicit BlockSparseMatrixHandle(std::shared_ptr<const dealii::BlockSparsityPattern> pattern);

    void reinit(std::shared_ptr<const dealii::BlockSparsityPattern> pattern);

    const dealii::BlockSparseMatrix<double> &native() const;
    dealii::BlockSparseMatrix<double> &native();
    BlockIndex rows() const;
    BlockIndex columns() const;
    const BlockSizes &row_sizes() const;
    const BlockSizes &column_sizes() const;
    std::uint64_t layout_generation() const;
    void validate_generation(std::uint64_t expected) const;

    void apply(BlockVectorHandle &destination, const BlockVectorHandle &source, bool transpose) const;
    void apply_flat(dealii::Vector<double> &destination,
                    const dealii::Vector<double> &source,
                    bool transpose,
                    std::uint64_t expected_generation) const;

  private:
    struct Storage
    {
      explicit Storage(std::shared_ptr<const dealii::BlockSparsityPattern> pattern);

      // SparseMatrix blocks observe this pattern, so it must outlive them.
      std::shared_ptr<const dealii::BlockSparsityPattern> pattern;
      dealii::BlockSparseMatrix<double> entries;
      BlockSizes row_sizes;
      BlockSizes column_sizes;
    };

    void multiply(dealii::BlockVector<double> &destination,
                  const dealii::BlockVector<double> &source,
                  bool transpose) const;

    std::unique_ptr<Storage> data;
    std::uint64_t generation = 0;
  };

  BlockSizes block_sizes(const dealii::BlockIndices &indices);
  BlockSizes block_offsets(const BlockSizes &sizes);
}

#endif
