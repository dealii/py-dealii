#include "components.h"

#include <deal.II/base/mg_level_object.h>
#include <deal.II/lac/full_matrix.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace py_dealii::multigrid
{
  namespace
  {
    void
    check_vector(const Vector &vector, const Vector::size_type expected)
    {
      if (vector.size() != expected)
        throw std::invalid_argument("the vector length must match the level matrix");
      if (!std::all_of(vector.begin(), vector.end(), [](const double value) {
            return std::isfinite(value);
          }))
        throw std::invalid_argument("the vector must contain finite values");
    }
  }

  void
  LevelMatrix::validate() const
  {
    validate_layout();
    if (entries->m() == 0 || entries->m() != entries->n())
      throw std::invalid_argument("a level matrix must be nonempty and square");
  }

  void
  LevelMatrix::validate_diagonal() const
  {
    validate();
    for (Matrix::size_type row = 0; row < entries->m(); ++row)
      {
        const double diagonal = entries->el(row, row);
        if (!std::isfinite(diagonal) || diagonal == 0.)
          throw std::invalid_argument("SOR requires a finite nonzero matrix diagonal");
      }
  }

  void
  Householder::initialize(const LevelMatrix &matrix)
  {
    matrix.validate();
    dealii::FullMatrix<double> dense;
    dense.copy_from(*matrix.entries);
    auto next = std::make_unique<CoarseSolver>(&dense);
    solver = std::move(next);
    dimension = dense.m();
  }

  const CoarseSolver &
  Householder::native() const
  {
    if (!solver)
      throw std::invalid_argument("initialize the coarse solver before use");
    return *solver;
  }

  Vector
  Householder::solve(const unsigned int level, const Vector &rhs) const
  {
    const auto &active = native();
    check_vector(rhs, dimension);
    Vector result(dimension);
    active(level, result, rhs);
    if (!std::all_of(result.begin(), result.end(), [](const double value) {
          return std::isfinite(value);
        }))
      throw std::runtime_error("the coarse solve produced a nonfinite result");
    return result;
  }

  Smoother::Smoother(const unsigned int steps, const bool symmetric, const bool transpose)
    : steps(steps), symmetric(symmetric), transpose(transpose)
  {
    set_steps(steps);
  }

  void
  Smoother::initialize(const unsigned int first_level,
                       std::vector<LevelMatrix> next_matrices,
                       const SOR::AdditionalData &data)
  {
    if (next_matrices.empty() ||
        next_matrices.size() > std::numeric_limits<unsigned int>::max() - first_level)
      throw std::invalid_argument("invalid level matrix range");
    if (!std::isfinite(data.relaxation) || data.relaxation <= 0. || data.relaxation >= 2.)
      throw std::invalid_argument("SOR relaxation must be finite and between 0 and 2");
    const unsigned int last_level = first_level + next_matrices.size() - 1;
    dealii::MGLevelObject<std::shared_ptr<const Matrix>> levels(first_level, last_level);
    for (unsigned int level = first_level; level <= last_level; ++level)
      {
        const auto &matrix = next_matrices[level - first_level];
        matrix.validate_diagonal();
        levels[level] = matrix.entries;
      }
    auto next = std::make_unique<LevelSmoother>(steps, false, symmetric, transpose);
    next->initialize(levels, data);
    // Destroy the previous native smoother before releasing its matrix owners.
    smoother = std::move(next);
    matrices = std::move(next_matrices);
    effective_data = data;
  }

  void
  Smoother::require_initialized() const
  {
    if (!smoother)
      throw std::invalid_argument("initialize the level smoother before use");
  }

  unsigned int
  Smoother::min_level() const
  {
    require_initialized();
    return smoother->min_level();
  }

  unsigned int
  Smoother::max_level() const
  {
    require_initialized();
    return smoother->max_level();
  }

  const LevelMatrix &
  Smoother::matrix_at(const unsigned int level) const
  {
    if (level < min_level() || level > max_level())
      throw std::invalid_argument("level is outside the smoother's matrix range");
    const auto &matrix = matrices[level - min_level()];
    matrix.validate_diagonal();
    return matrix;
  }

  const LevelSmoother &
  Smoother::native() const
  {
    require_initialized();
    for (const auto &matrix : matrices)
      matrix.validate_diagonal();
    return *smoother;
  }

  Vector
  Smoother::apply(const unsigned int level, const Vector &rhs) const
  {
    const auto &matrix = matrix_at(level);
    check_vector(rhs, matrix.entries->m());
    Vector solution(rhs.size());
    smoother->apply(level, solution, rhs);
    return solution;
  }

  Vector
  Smoother::smooth(const unsigned int level, Vector solution, const Vector &rhs) const
  {
    const auto &matrix = matrix_at(level);
    check_vector(solution, matrix.entries->m());
    check_vector(rhs, matrix.entries->m());
    smoother->smooth(level, solution, rhs);
    return solution;
  }

  void
  Smoother::set_steps(const unsigned int value)
  {
    if (value == 0)
      throw std::invalid_argument("smoothing steps must be positive");
    steps = value;
    if (smoother)
      smoother->set_steps(value);
  }

  void
  Smoother::set_symmetric(const bool value)
  {
    symmetric = value;
    if (smoother)
      smoother->set_symmetric(value);
  }

  void
  Smoother::set_transpose(const bool value)
  {
    transpose = value;
    if (smoother)
      smoother->set_transpose(value);
  }

  SOR::AdditionalData
  Smoother::settings() const
  {
    require_initialized();
    return effective_data;
  }
}
