#include "linear/serial_block.h"

#include <deal.II/lac/block_sparsity_pattern.h>

#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace
{
  void require_values(const dealii::Vector<double> &actual,
                      const std::vector<double> &expected)
  {
    if (actual.size() != expected.size())
      throw std::runtime_error("flat action changed the vector size");
    for (unsigned int i = 0; i < expected.size(); ++i)
      if (std::abs(actual[i] - expected[i]) > 1e-14)
        throw std::runtime_error("flat action returned an incorrect entry");
  }
}

int main()
{
  using namespace py_dealii::linear;
  const BlockSizes rows{2, 0, 1};
  const BlockSizes columns{0, 4};
  dealii::BlockDynamicSparsityPattern dynamic(rows, columns);
  dynamic.add(0, 0);
  dynamic.add(1, 1);
  dynamic.add(2, 3);

  auto compressed = std::make_shared<dealii::BlockSparsityPattern>();
  compressed->copy_from(dynamic);
  BlockSparseMatrixHandle matrix(compressed);
  if (matrix.row_sizes() != rows || matrix.column_sizes() != columns)
    throw std::runtime_error("native matrix lost empty or rectangular block extents");
  matrix.native().set(0, 0, 2.);
  matrix.native().set(1, 1, 3.);
  matrix.native().set(2, 3, 5.);
  const auto generation = matrix.layout_generation();

  dealii::Vector<double> source(4), destination(3), transpose(4);
  for (unsigned int i = 0; i < 4; ++i)
    source[i] = i + 1.;
  matrix.apply_flat(destination, source, false, generation);
  require_values(destination, {2., 6., 20.});
  matrix.apply_flat(transpose, destination, true, generation);
  require_values(transpose, {4., 18., 0., 100.});

  matrix.reinit(compressed);
  bool rejected = false;
  try
    {
      matrix.apply_flat(destination, source, false, generation);
    }
  catch (const std::invalid_argument &)
    {
      rejected = true;
    }
  if (!rejected)
    throw std::runtime_error("flat action accepted a stale matrix layout");
  require_values(destination, {2., 6., 20.});
}
