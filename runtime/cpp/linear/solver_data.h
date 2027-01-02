#ifndef PY_DEALII_SOLVER_DATA_H
#define PY_DEALII_SOLVER_DATA_H

#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/solver_richardson.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/vector.h>

#include <variant>

namespace py_dealii::linear
{
  using CGData = dealii::SolverCG<dealii::Vector<double>>::AdditionalData;
  using NativeGMRESData = dealii::SolverGMRES<dealii::Vector<double>>::AdditionalData;

  struct GMRESData : NativeGMRESData
  {
    using NativeGMRESData::NativeGMRESData;
    bool residual_was_set = false;
  };
  using UMFPACKData = dealii::SparseDirectUMFPACK::AdditionalData;
  using RichardsonData = dealii::SolverRichardson<dealii::Vector<double>>::AdditionalData;
  using SolverData = std::variant<CGData, GMRESData, UMFPACKData, RichardsonData>;
} // namespace py_dealii::linear

#endif
