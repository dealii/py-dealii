#include "action/matrix_free_action.h"

#include <deal.II/base/function_lib.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <iostream>
#include <random>

namespace {
using namespace dealii;
using namespace py_dealii::assembly;
using namespace py_dealii::action;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
void close(double actual, double expected) {
  require(std::abs(actual - expected) < 1e-11 * std::max(1., std::abs(expected)),
          "Vector action comparison failed");
}

// Off-diagonal component/derivative couplings distinguish a transpose and
// component permutations. Deliberately use a noncanonical slot order.
double entry(unsigned int r, unsigned int c, unsigned int problem) {
  if (problem == 0)
    return r == c && r != 1 && r != 3 ? 1. : 0.;
  return r == c ? 2. + r
               : ((r + 2 * c) % 5 == 0 ? 0.25 * (r + 1) - 0.125 * c : 0.);
}

template <typename Values, typename Gradients>
auto sample(unsigned int s, const Values &value, const Gradients &gradient) {
  switch (s) {
    case 0: return gradient[1][1];
    case 1: return value[0];
    case 2: return gradient[0][0];
    case 3: return value[1];
    case 4: return gradient[1][0];
    default: return gradient[0][1];
  }
}

void check(unsigned int degree, unsigned int problem) {
  Triangulation<2> mesh;
  GridGenerator::subdivided_hyper_cube(mesh, 3, 0, 1, true);
  mesh.begin_active()->set_refine_flag();
  std::next(mesh.begin_active())->set_refine_flag();
  mesh.execute_coarsening_and_refinement();
  GridTools::transform([](const Point<2> &p) {
    return Point<2>(p[0] + 0.13 * p[0] * p[1], p[1] + 0.07 * p[0]);
  }, mesh);
  FESystem<2> fe(FE_Q<2>(degree), 2);
  MappingQ1<2> mapping;
  QGauss<2> quadrature(degree + 2);
  DoFHandler<2> dofs(mesh);
  dofs.distribute_dofs(fe);
  const auto n = dofs.n_dofs();
  AffineConstraints<double> constraints;
  DoFTools::make_hanging_node_constraints(dofs, constraints);
  require(constraints.n_constraints() > 0, "Missing vector hanging nodes");
  VectorTools::interpolate_boundary_values(
      mapping, dofs, 0, Functions::ConstantFunction<2>(1.25, 2), constraints);
  VectorTools::interpolate_boundary_values(
      mapping, dofs, 1, Functions::ConstantFunction<2>(-0.75, 2), constraints);
  constraints.close();
  const CellFormLayout form{2,
    {BasisSlot::gradient(1, 1), BasisSlot::value(0),
     BasisSlot::gradient(0, 0), BasisSlot::value(1),
     BasisSlot::gradient(1, 0), BasisSlot::gradient(0, 1)},
    {BasisSlot::gradient(1, 1), BasisSlot::value(0),
     BasisSlot::gradient(0, 0), BasisSlot::value(1),
     BasisSlot::gradient(1, 0), BasisSlot::gradient(0, 1)}};
  MatrixFreeVectorAction<2, 2> action(dofs, mapping, QGauss<1>(degree + 2),
                                     constraints, form);
  using Action = MatrixFreeVectorAction<2, 2>;
  using Number = Action::Number;
  typename Action::Evaluation state_evaluation(action.data());
  std::mt19937 generator(23017);
  std::uniform_real_distribution<double> random(-1, 1);
  Vector<double> source(n), state(n), previous;
  for (auto &v : source) v = random(generator);
  for (auto &v : state) v = random(generator);
  constraints.distribute(state);
  Vector<double> lifting(n);
  constraints.distribute(lifting);
  require(lifting.linfty_norm() > 1., "Missing nonzero vector state");
  double scale = 1.;
  for (unsigned int stage = 0; stage < 2; ++stage) {
    if (stage == 1) {
      scale = 1.7;
      state *= 0.3;
      constraints.distribute(state);
    }
    std::vector<Number> coefficients;
    bool partial = false;
    auto prepare = [&](const auto &phi, unsigned int batch, unsigned int active) {
      partial |= active < Number::size();
      // Physical state is gathered separately, preserving its nonzero BCs.
      state_evaluation.reinit(batch);
      state_evaluation.read_dof_values_plain(state);
      state_evaluation.evaluate(EvaluationFlags::values);
      coefficients.resize(phi.n_q_points);
      for (unsigned int q = 0; q < phi.n_q_points; ++q) {
        const auto u = state_evaluation.get_value(q);
        coefficients[q] = scale * (1. + 0.1 * u[0] * u[0] + 0.2 * u[1] * u[1]);
        for (unsigned int lane = active; lane < Number::size(); ++lane)
          coefficients[q][lane] = coefficients[q][0];
      }
    };
    auto kernel = [&](unsigned int q, const auto &h, Number *out, auto) {
      for (unsigned int r = 0; r < 6; ++r) {
        out[r] = 0.;
        for (unsigned int c = 0; c < 6; ++c)
          out[r] += coefficients[q] * entry(r, c, problem) * h[c];
      }
      return 0;
    };
    Vector<double> actual;
    action.apply(source, actual, prepare, kernel);
    require(partial, "Missing vector partial SIMD batch");
    if (stage == 1) {
      Vector<double> difference(actual);
      difference -= previous;
      require(difference.l2_norm() > 1e-4, "State/material update was not observed");
    }
    previous = actual;

    // Independent FEValues weak action and generic P07 assembled matrix.
    AffineConstraints<double> increments;
    increments.copy_from(constraints);
    for (const auto &line : constraints.get_lines())
      increments.set_inhomogeneity(line.index, 0.);
    Vector<double> direction(source), reference(n);
    increments.distribute(direction);
    DynamicSparsityPattern dynamic(n, n);
    DoFTools::make_sparsity_pattern(dofs, dynamic, increments, false);
    SparsityPattern pattern;
    pattern.copy_from(dynamic);
    SparseMatrix<double> matrix(pattern);
    FEValues<2> values(mapping, fe, quadrature,
                        update_values | update_gradients | update_JxW_values);
    const FEValuesExtractors::Vector field(0);
    std::vector<Tensor<1, 2>> state_values(quadrature.size());
    std::vector<Tensor<1, 2>> direction_values(quadrature.size());
    std::vector<Tensor<2, 2>> direction_gradients(quadrature.size());
    std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
    for (const auto &cell : dofs.active_cell_iterators()) {
      values.reinit(cell);
      cell->get_dof_indices(indices);
      values[field].get_function_values(state, state_values);
      values[field].get_function_values(direction, direction_values);
      values[field].get_function_gradients(direction, direction_gradients);
      std::vector<double> coefficient(quadrature.size());
      Vector<double> local(fe.n_dofs_per_cell());
      for (const auto q : values.quadrature_point_indices()) {
        const auto &u = state_values[q];
        coefficient[q] = scale * (1. + 0.1 * u[0] * u[0] + 0.2 * u[1] * u[1]);
        for (unsigned int i = 0; i < indices.size(); ++i)
          for (unsigned int r = 0; r < 6; ++r)
            for (unsigned int c = 0; c < 6; ++c)
              local[i] += values.JxW(q) * coefficient[q] * entry(r, c, problem) *
                sample(r, values[field].value(i, q), values[field].gradient(i, q)) *
                sample(c, direction_values[q], direction_gradients[q]);
      }
      increments.distribute_local_to_global(local, indices, reference);
      CellTensor cell_matrix;
      assemble_cell(values, form, [&](unsigned int q, double *out) {
        for (unsigned int r = 0; r < 6; ++r)
          for (unsigned int c = 0; c < 6; ++c)
            out[6 * r + c] = coefficient[q] * entry(r, c, problem);
        return 0;
      }, cell_matrix);
      increments.distribute_local_to_global(cell_matrix.matrix, indices, matrix);
    }
    Vector<double> free_source(source), assembled(n);
    constraints.set_zero(free_source);
    matrix.vmult(assembled, free_source);
    for (unsigned int i = 0; i < n; ++i) {
      close(actual[i], reference[i]);
      close(actual[i], constraints.is_constrained(i) ? 0. : assembled[i]);
    }
    if (problem == 1) {
      Vector<double> transposed(n);
      matrix.Tvmult(transposed, free_source);
      transposed -= assembled;
      require(transposed.l2_norm() > 1e-4, "Vector fixture cannot detect transpose");
    }
    Vector<double> alias(source);
    action.apply(alias, alias, prepare, kernel);
    alias -= actual;
    close(alias.l2_norm(), 0.);
  }
  std::cout << "vector Q" << degree << " problem=" << problem
            << " SIMD=" << Number::size()
            << " partial=1 assembled/FEValues/MatrixFree/state-update PASS\n";
}
} // namespace
int main() {
  try {
    for (unsigned int degree : {1u, 2u})
      for (unsigned int problem : {0u, 1u}) check(degree, problem);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
