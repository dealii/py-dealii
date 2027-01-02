#include "serial_block.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace py_dealii::linear
{
  void validate_block_sizes(const BlockSizes &sizes)
  {
    if (sizes.size() > std::numeric_limits<unsigned int>::max())
      throw std::invalid_argument("the number of blocks exceeds the native range");

    const auto limit = std::min<BlockIndex>(
      std::numeric_limits<BlockIndex>::max() - 1, std::numeric_limits<std::int64_t>::max());
    BlockIndex total = 0;
    for (const auto size : sizes)
      {
        if (size > limit - total)
          throw std::invalid_argument("the sum of block sizes exceeds the native index range");
        total += size;
      }
  }

  BlockSizes block_sizes(const dealii::BlockIndices &indices)
  {
    BlockSizes sizes(indices.size());
    for (unsigned int i = 0; i < sizes.size(); ++i)
      sizes[i] = indices.block_size(i);
    return sizes;
  }

  BlockSizes block_offsets(const BlockSizes &sizes)
  {
    BlockSizes offsets{0};
    for (const auto size : sizes)
      offsets.push_back(offsets.back() + size);
    return offsets;
  }

  BlockVectorHandle::BlockVectorHandle(const BlockSizes &sizes)
  {
    reinit(sizes);
  }

  void BlockVectorHandle::reinit(const BlockSizes &new_sizes)
  {
    validate_block_sizes(new_sizes);
    auto candidate = std::make_unique<dealii::BlockVector<double>>(new_sizes);
    sizes = new_sizes;
    data = std::move(candidate);
    ++generation;
  }

  const dealii::BlockVector<double> &BlockVectorHandle::native() const { return *data; }
  dealii::BlockVector<double> &BlockVectorHandle::native() { return *data; }
  const BlockSizes &BlockVectorHandle::block_sizes() const { return sizes; }
  std::uint64_t BlockVectorHandle::layout_generation() const { return generation; }

  void BlockVectorHandle::validate_generation(const std::uint64_t expected) const
  {
    if (expected != generation)
      throw std::invalid_argument("the vector block refers to a stale layout after reinitialization");
  }

  BlockSparseMatrixHandle::Storage::Storage(
    std::shared_ptr<const dealii::BlockSparsityPattern> sparsity)
    : pattern(std::move(sparsity))
    , entries(*pattern)
    , row_sizes(block_sizes(pattern->get_row_indices()))
    , column_sizes(block_sizes(pattern->get_column_indices()))
  {}

  BlockSparseMatrixHandle::BlockSparseMatrixHandle(
    std::shared_ptr<const dealii::BlockSparsityPattern> pattern)
  {
    reinit(std::move(pattern));
  }

  void BlockSparseMatrixHandle::reinit(std::shared_ptr<const dealii::BlockSparsityPattern> pattern)
  {
    if (!pattern || !pattern->is_compressed())
      throw std::invalid_argument("a compressed block sparsity pattern is required");
    auto candidate = std::make_unique<Storage>(std::move(pattern));
    data = std::move(candidate);
    ++generation;
  }

  const dealii::BlockSparseMatrix<double> &BlockSparseMatrixHandle::native() const
  {
    return data->entries;
  }

  dealii::BlockSparseMatrix<double> &BlockSparseMatrixHandle::native() { return data->entries; }
  BlockIndex BlockSparseMatrixHandle::rows() const { return native().m(); }
  BlockIndex BlockSparseMatrixHandle::columns() const { return native().n(); }
  const BlockSizes &BlockSparseMatrixHandle::row_sizes() const { return data->row_sizes; }
  const BlockSizes &BlockSparseMatrixHandle::column_sizes() const { return data->column_sizes; }
  std::uint64_t BlockSparseMatrixHandle::layout_generation() const { return generation; }

  void BlockSparseMatrixHandle::validate_generation(const std::uint64_t expected) const
  {
    if (expected != generation)
      throw std::invalid_argument("the matrix block refers to a stale layout after reinitialization");
  }

  void BlockSparseMatrixHandle::multiply(dealii::BlockVector<double> &dst,
                                        const dealii::BlockVector<double> &src,
                                        const bool transpose) const
  {
    const auto &matrix = native();
    if (rows() == 0 || columns() == 0)
      {
        dst = 0.;
        return;
      }

    const auto has_empty_block = [](const auto &sizes) {
      return std::find(sizes.begin(), sizes.end(), 0) != sizes.end();
    };
    if (!has_empty_block(row_sizes()) && !has_empty_block(column_sizes()))
      {
        if (transpose)
          matrix.Tvmult(dst, src);
        else
          matrix.vmult(dst, src);
        return;
      }

    // Some native block multiplication paths assume the first scalar block
    // has a nonzero extent. Accumulate only the nonempty native blocks here.
    dst = 0.;
    for (unsigned int i = 0; i < matrix.n_block_rows(); ++i)
      for (unsigned int j = 0; j < matrix.n_block_cols(); ++j)
        {
          const auto &block = matrix.block(i, j);
          if (block.m() == 0 || block.n() == 0)
            continue;
          if (transpose)
            block.Tvmult_add(dst.block(j), src.block(i));
          else
            block.vmult_add(dst.block(i), src.block(j));
        }
  }

  void BlockSparseMatrixHandle::apply(BlockVectorHandle &destination,
                                      const BlockVectorHandle &source,
                                      const bool transpose) const
  {
    const auto &input = transpose ? row_sizes() : column_sizes();
    const auto &output = transpose ? column_sizes() : row_sizes();
    if (source.block_sizes() != input || destination.block_sizes() != output)
      throw std::invalid_argument("vector block sizes must match the matrix operand layouts");

    if (&destination == &source)
      {
        dealii::BlockVector<double> temporary(output);
        multiply(temporary, source.native(), transpose);
        for (unsigned int i = 0; i < output.size(); ++i)
          destination.native().block(i) = temporary.block(i);
      }
    else
      multiply(destination.native(), source.native(), transpose);
  }

  void BlockSparseMatrixHandle::apply_flat(dealii::Vector<double> &destination,
                                           const dealii::Vector<double> &source,
                                           const bool transpose,
                                           const std::uint64_t expected_generation) const
  {
    validate_generation(expected_generation);
    if (source.size() != (transpose ? rows() : columns()) ||
        destination.size() != (transpose ? columns() : rows()))
      throw std::invalid_argument("flat vector sizes must match the matrix operand dimensions");

    dealii::BlockVector<double> input(transpose ? row_sizes() : column_sizes());
    dealii::BlockVector<double> output(transpose ? column_sizes() : row_sizes());
    BlockIndex offset = 0;
    for (unsigned int i = 0; i < input.n_blocks(); ++i)
      {
        auto &block = input.block(i);
        if (block.size() != 0)
          std::copy_n(source.begin() + offset, block.size(), block.begin());
        offset += block.size();
      }
    multiply(output, input, transpose);
    offset = 0;
    for (unsigned int i = 0; i < output.n_blocks(); ++i)
      {
        const auto &block = output.block(i);
        if (block.size() != 0)
          std::copy(block.begin(), block.end(), destination.begin() + offset);
        offset += block.size();
      }
  }
}
