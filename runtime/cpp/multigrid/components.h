#ifndef PY_DEALII_MULTIGRID_COMPONENTS_H
#define PY_DEALII_MULTIGRID_COMPONENTS_H

#include <deal.II/lac/precondition.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/multigrid/mg_coarse.h>
#include <deal.II/multigrid/mg_smoother.h>

#include <functional>
#include <memory>
#include <vector>

namespace py_dealii::multigrid
{
  using Matrix = dealii::SparseMatrix<double>;
  using Vector = dealii::Vector<double>;
  using CoarseSolver = dealii::MGCoarseGridHouseholder<double, Vector>;
  using SOR = dealii::PreconditionSOR<Matrix>;
  using LevelSmoother = dealii::mg::SmootherRelaxation<SOR, Vector>;

  struct LevelMatrix
  {
    std::shared_ptr<const Matrix> entries;
    std::function<void()> validate_layout;

    void validate() const;
    void validate_diagonal() const;
  };

  class Householder
  {
  public:
    void initialize(const LevelMatrix &matrix);
    Vector solve(unsigned int level, const Vector &rhs) const;
    const CoarseSolver &native() const;

  private:
    std::unique_ptr<CoarseSolver> solver;
    dealii::types::global_dof_index dimension = 0;
  };

  class Smoother
  {
  public:
    Smoother(unsigned int steps, bool symmetric, bool transpose);
    void initialize(unsigned int first_level,
                    std::vector<LevelMatrix> matrices,
                    const SOR::AdditionalData &data);
    Vector apply(unsigned int level, const Vector &rhs) const;
    Vector smooth(unsigned int level, Vector solution, const Vector &rhs) const;
    const LevelSmoother &native() const;

    unsigned int min_level() const;
    unsigned int max_level() const;

    unsigned int get_steps() const { return steps; }
    void set_steps(unsigned int value);
    bool get_symmetric() const { return symmetric; }
    void set_symmetric(bool value);
    bool get_transpose() const { return transpose; }
    void set_transpose(bool value);
    SOR::AdditionalData settings() const;

  private:
    const LevelMatrix &matrix_at(unsigned int level) const;
    void require_initialized() const;

    std::vector<LevelMatrix> matrices;
    std::unique_ptr<LevelSmoother> smoother;
    SOR::AdditionalData effective_data;
    unsigned int steps;
    bool symmetric;
    bool transpose;
  };
}

#endif
