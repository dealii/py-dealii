#include "linear/block_ssor.h"

#include <deal.II/lac/dynamic_sparsity_pattern.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace py_dealii::linear
{
  namespace
  {
    using Index = dealii::types::global_dof_index;

    void validate_options(const BlockSSORMatrix &matrix, const BlockSSORData &data)
    {
      if (data.block_size == 0 || matrix.m() == 0 || matrix.m() != matrix.n() ||
          matrix.m() % data.block_size != 0 ||
          matrix.m() / data.block_size > std::numeric_limits<unsigned int>::max() ||
          !matrix.get_sparsity_pattern().is_compressed())
        throw std::invalid_argument("BlockSSOR requires a nonempty compressed square matrix and a dividing block_size");
      if (!std::isfinite(data.relaxation) || data.relaxation <= 0. || data.relaxation >= 2.)
        throw std::invalid_argument("BlockSSOR requires 0 < relaxation < 2");
      if (data.threshold != 0.)
        throw std::invalid_argument("this native BlockSSOR implementation uses a fixed SVD threshold");
    }

    // Validate before entering the native inversion code, whose checks can be
    // compiled out. Scale partial pivoting to the largest block entry.
    void check_diagonal_block(std::vector<double> block, const Index width)
    {
      double scale = 0.;
      for (const auto value : block)
        {
          if (!std::isfinite(value))
            throw std::invalid_argument("BlockSSOR diagonal blocks must contain finite values");
          scale = std::max(scale, std::abs(value));
        }
      if (scale == 0.)
        throw std::invalid_argument("BlockSSOR requires nonsingular diagonal blocks");
      for (auto &value : block)
        value /= scale;

      constexpr auto tolerance = 16. * std::numeric_limits<double>::epsilon();
      for (Index column = 0; column < width; ++column)
        {
          Index pivot = column;
          for (Index row = column + 1; row < width; ++row)
            if (std::abs(block[row * width + column]) > std::abs(block[pivot * width + column]))
              pivot = row;
          if (std::abs(block[pivot * width + column]) <= tolerance)
            throw std::invalid_argument("BlockSSOR requires nonsingular diagonal blocks");
          for (Index j = column; j < width; ++j)
            std::swap(block[pivot * width + j], block[column * width + j]);
          for (Index row = column + 1; row < width; ++row)
            {
              const auto factor = block[row * width + column] / block[column * width + column];
              for (Index j = column + 1; j < width; ++j)
                block[row * width + j] -= factor * block[column * width + j];
            }
        }
    }

    std::vector<double> diagonal_values(const BlockSSORMatrix &matrix, const Index width)
    {
      if (width > std::vector<double>().max_size() / matrix.m())
        throw std::invalid_argument("BlockSSOR diagonal blocks exceed the supported storage size");
      std::vector<double> values;
      values.reserve(std::size_t(matrix.m()) * width);
      for (Index row = 0; row < matrix.m(); ++row)
        {
          const Index start = row - row % width;
          for (Index local_column = 0; local_column < width; ++local_column)
            values.push_back(matrix.el(row, start + local_column));
        }
      return values;
    }

    void copy_entries(const BlockSSORMatrix &source, BlockSSORMatrix &destination)
    {
      for (const auto &entry : source)
        destination.set(entry.row(), entry.column(), entry.value());
    }
  }

  BlockSSORSetup::BlockSSORSetup(std::shared_ptr<const BlockSSORMatrix> matrix,
                                 std::function<void()> validate,
                                 const BlockSSORData &settings)
    : owner(std::move(matrix)), validate_layout(std::move(validate)), data(settings),
      inverted(settings.invert_diagonal)
  {
    validate_layout();
    validate_options(*owner, data);
    const auto width = data.block_size;
    diagonal = diagonal_values(*owner, width);
    const std::size_t per_block = std::size_t(width) * width;
    for (auto begin = diagonal.begin(); begin != diagonal.end(); begin += per_block)
      {
        if (data.same_diagonal && !std::equal(begin, begin + per_block, diagonal.begin()))
          throw std::invalid_argument("BlockSSOR same_diagonal requires identical diagonal blocks");
        check_diagonal_block({begin, begin + per_block}, width);
      }

    // Native inversion reuses a dense work block. Explicit zeros prevent an
    // absent sparse entry from retaining a value from the preceding block.
    const auto &pattern = owner->get_sparsity_pattern();
    bool complete = true;
    for (Index row = 0; complete && row < owner->m(); ++row)
      for (Index local_column = 0; local_column < width; ++local_column)
        if (!pattern.exists(row, row - row % width + local_column))
          {
            complete = false;
            break;
          }
    if (!complete)
      {
        dealii::DynamicSparsityPattern padded(owner->m(), owner->n());
        for (const auto &entry : *owner)
          padded.add(entry.row(), entry.column());
        for (Index row = 0; row < owner->m(); ++row)
          for (Index local_column = 0; local_column < width; ++local_column)
            padded.add(row, row - row % width + local_column);
        padded_pattern = std::make_unique<dealii::SparsityPattern>();
        padded_pattern->copy_from(padded);
        padded_matrix = std::make_unique<BlockSSORMatrix>(*padded_pattern);
        copy_entries(*owner, *padded_matrix);
      }
    preconditioner.initialize(padded_matrix ? *padded_matrix : *owner, data);
  }

  const NativeBlockSSOR &BlockSSORSetup::prepare(const BlockSSORMatrix &matrix)
  {
    validate_layout();
    if (&matrix != owner.get())
      throw std::invalid_argument("BlockSSOR was initialized for a different matrix");
    if (diagonal_values(matrix, data.block_size) != diagonal)
      throw std::invalid_argument("BlockSSOR diagonal blocks changed; initialize the preconditioner again");
    if (padded_matrix)
      copy_entries(matrix, *padded_matrix);
    if (!inverted)
      {
        // SSOR also needs stored, uninverted diagonal blocks during vmult.
        preconditioner.invert_diagblocks();
        inverted = true;
      }
    return preconditioner;
  }

  std::vector<double> BlockSSORSetup::apply(const std::vector<double> &source)
  {
    if (source.size() != owner->m() ||
        !std::all_of(source.begin(), source.end(), [](double value) { return std::isfinite(value); }))
      throw std::invalid_argument("BlockSSOR source must be a finite vector matching the matrix size");
    const dealii::Vector<double> input(source.begin(), source.end());
    dealii::Vector<double> result(input.size());
    prepare(*owner).vmult(result, input);
    if (!std::all_of(result.begin(), result.end(), [](double value) { return std::isfinite(value); }))
      throw std::invalid_argument("BlockSSOR produced a nonfinite vector");
    return {result.begin(), result.end()};
  }
}
