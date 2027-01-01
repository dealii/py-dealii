#include <deal.II/base/mpi.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/petsc_sparse_matrix.h>
#include <deal.II/lac/petsc_vector.h>

#include <iomanip>
#include <iostream>
#include <vector>

int
main(int argc, char **argv)
{
  using namespace dealii;
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  const auto comm = MPI_COMM_WORLD;
  const auto rank = Utilities::MPI::this_mpi_process(comm);
  const auto ranks = Utilities::MPI::n_mpi_processes(comm);
  constexpr unsigned int global_size = 4;
  if (ranks != 1 && ranks != 2)
    return 2;

  const auto width = global_size / ranks;
  const auto first = width * rank;
  const auto next = width * ((rank + 1) % ranks);
  IndexSet owned(global_size);
  owned.add_range(first, first + width);

  PETScWrappers::MPI::Vector x(owned, comm), y(owned, comm);
  std::vector<types::global_dof_index> indices(owned.begin(), owned.end());
  std::vector<PetscScalar> x_values(width);
  for (unsigned int i = 0; i < width; ++i)
    x_values[i] = indices[i] + 1.;
  x.set(indices, x_values);
  x.compress(VectorOperation::insert);
  x.add(std::vector<types::global_dof_index>{next}, std::vector<PetscScalar>{2. + rank});
  x.compress(VectorOperation::add);
  if (rank == 0)
    x.add(std::vector<types::global_dof_index>{global_size - 1}, std::vector<PetscScalar>{1.25});
  x.compress(VectorOperation::add);

  DynamicSparsityPattern pattern(global_size, global_size);
  for (unsigned int row = 0; row < global_size; ++row)
    for (unsigned int column = 0; column < global_size; ++column)
      pattern.add(row, column);
  PETScWrappers::MPI::SparseMatrix matrix;
  matrix.reinit(owned, owned, pattern, comm);
  for (const auto i : owned)
    matrix.set(i, i, 2. + i);
  matrix.compress(VectorOperation::insert);
  for (const auto i : owned)
    matrix.add(i, i, 0.25);
  matrix.add(next, first + width - 1, 0.5 * (rank + 1));
  matrix.compress(VectorOperation::add);
  matrix.vmult(y, x);

  const double l1 = x.l1_norm(), l2 = x.l2_norm(), linfty = x.linfty_norm();
  std::vector<double> local{double(rank), double(first), double(width), l1, l2, linfty};
  for (const auto i : owned)
    local.push_back(x(i));
  for (const auto i : owned)
    local.push_back(y(i));
  for (const auto i : owned)
    for (unsigned int j = 0; j < global_size; ++j)
      local.push_back(matrix.el(i, j));

  const auto result = Utilities::MPI::gather(comm, local, 0);
  if (rank == 0)
    {
      std::cout << std::setprecision(17);
      for (const auto &row : result)
        {
          for (const auto value : row)
            std::cout << value << ' ';
          std::cout << '\n';
        }
    }
}
