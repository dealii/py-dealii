#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/grid/cell_data.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/matrix_free/fe_evaluation.h>
#include <deal.II/matrix_free/matrix_free.h>

#include <cmath>
#include <iostream>

namespace {
using namespace dealii;

void check(unsigned int degree, unsigned int subdivisions, unsigned int order) {
  Triangulation<2> mesh;
  if (subdivisions == 0) {
    CellData<2> cell;
    cell.vertices = {0, 1, 2};
    mesh.create_triangulation(
        {Point<2>(0, 0), Point<2>(2.3, 0.1), Point<2>(0.2, 0.8)}, {cell}, SubCellData());
  } else
    GridGenerator::subdivided_hyper_rectangle_with_simplices(
        mesh, {subdivisions, 1}, Point<2>(0, 0), Point<2>(2.3, 0.8));

  const FE_SimplexP<2> element(degree);
  const MappingFE<2> mapping(FE_SimplexP<2>(1));
  const QGaussSimplex<2> quadrature(order);
  DoFHandler<2> dofs(mesh);
  dofs.distribute_dofs(element);
  AffineConstraints<double> constraints;
  constraints.add_line(0);
  constraints.add_entry(0, 1, 0.3);
  constraints.close();

  // Exercise deal.II directly. Full-dimensional quadrature selects the
  // simplex shape tables rather than a tensor product of a line rule.
  MatrixFree<2, double> data;
  MatrixFree<2, double>::AdditionalData options;
  options.tasks_parallel_scheme = MatrixFree<2, double>::AdditionalData::none;
  options.mapping_update_flags =
      update_quadrature_points | update_JxW_values | update_gradients;
  data.reinit(mapping, dofs, constraints, quadrature, options);
  FEEvaluation<2, -1, 0, 1, double> phi(data), coefficient(data);
  FEValues<2> reference(mapping, element, quadrature,
                        options.mapping_update_flags | update_values);
  Vector<double> source(dofs.n_dofs()), lifted(dofs.n_dofs()),
      actual(dofs.n_dofs()), expected(dofs.n_dofs());
  for (unsigned int i = 0; i < dofs.n_dofs(); ++i)
    source[i] = std::sin(i + 1.);
  lifted = source;
  constraints.distribute(lifted);

  const auto flags = EvaluationFlags::values | EvaluationFlags::gradients;
  const unsigned int cells = mesh.n_active_cells();
  constexpr unsigned int width = VectorizedArray<double>::size();
  AssertThrow(data.n_cell_batches() == (cells + width - 1) / width,
              ExcMessage("Unexpected cell batch count"));
  const unsigned int last_batch = data.n_cell_batches() - 1;
  AssertThrow(data.n_active_entries_per_cell_batch(last_batch) == cells - last_batch * width,
              ExcMessage("Unexpected final batch size"));
  std::vector<double> values(quadrature.size()), coefficients(quadrature.size());
  std::vector<Tensor<1, 2>> gradients(quadrature.size());
  double max_sample_error = 0;
  for (unsigned int batch = 0; batch < data.n_cell_batches(); ++batch) {
    phi.reinit(batch);
    phi.gather_evaluate(source, flags);
    coefficient.reinit(batch);
    coefficient.read_dof_values_plain(source);
    coefficient.evaluate(EvaluationFlags::values);
    AssertThrow(phi.n_q_points == quadrature.size(), ExcInternalError());
    for (unsigned int lane = 0; lane < data.n_active_entries_per_cell_batch(batch); ++lane) {
      reference.reinit(data.get_cell_iterator(batch, lane));
      reference.get_function_values(lifted, values);
      reference.get_function_values(source, coefficients);
      reference.get_function_gradients(lifted, gradients);
      // The physical points and weights detect a wrong rule or mapping.
      // Distinct nodal values and gradients detect an incorrect basis order.
      for (unsigned int q : reference.quadrature_point_indices()) {
        max_sample_error = std::max({
            max_sample_error, std::abs(phi.JxW(q)[lane] - reference.JxW(q)),
            std::abs(phi.get_value(q)[lane] - values[q]),
            std::abs(coefficient.get_value(q)[lane] - coefficients[q])});
        for (unsigned int d = 0; d < 2; ++d)
          max_sample_error = std::max({
              max_sample_error,
              std::abs(phi.quadrature_point(q)[d][lane] - reference.quadrature_point(q)[d]),
              std::abs(phi.get_gradient(q)[d][lane] - gradients[q][d])});
      }
    }
    for (unsigned int q = 0; q < phi.n_q_points; ++q) {
      phi.submit_value((2. + coefficient.get_value(q)) * phi.get_value(q), q);
      phi.submit_gradient(phi.get_gradient(q), q);
    }
    phi.integrate_scatter(flags, actual);
  }

  DynamicSparsityPattern pattern(dofs.n_dofs(), dofs.n_dofs());
  DoFTools::make_sparsity_pattern(dofs, pattern, constraints, false);
  SparsityPattern sparsity;
  sparsity.copy_from(pattern);
  SparseMatrix<double> matrix(sparsity);
  FullMatrix<double> local(element.n_dofs_per_cell(), element.n_dofs_per_cell());
  std::vector<types::global_dof_index> indices(element.n_dofs_per_cell());
  for (const auto &cell : dofs.active_cell_iterators()) {
    reference.reinit(cell);
    reference.get_function_values(source, coefficients);
    local = 0;
    for (const unsigned int q : reference.quadrature_point_indices())
      for (const unsigned int i : reference.dof_indices())
        for (const unsigned int j : reference.dof_indices())
          local(i, j) += ((2 + coefficients[q]) * reference.shape_value(i, q) *
                             reference.shape_value(j, q) +
                         reference.shape_grad(i, q) * reference.shape_grad(j, q)) *
                        reference.JxW(q);
    cell->get_dof_indices(indices);
    constraints.distribute_local_to_global(local, indices, matrix);
  }
  matrix.vmult(expected, lifted);
  constraints.set_zero(expected);
  AssertThrow(actual[0] == 0, ExcMessage("Constrained output is nonzero"));
  actual -= expected;
  std::cout << "P" << degree << " cells=" << cells << " points=" << quadrature.size()
            << " batches=" << data.n_cell_batches()
            << " final=" << data.n_active_entries_per_cell_batch(last_batch)
            << " width=" << width << " sample error=" << max_sample_error
            << " action error=" << actual.linfty_norm() << '\n';
  AssertThrow(max_sample_error < 1e-11 &&
                  actual.linfty_norm() < 1e-11 * std::max(1.0, expected.linfty_norm()),
              ExcMessage("Simplex MatrixFree and the FEValues reference differ"));
}
} // namespace

int main() {
  check(1, 0, 1);
  for (const unsigned int degree : {1U, 2U})
    for (const unsigned int subdivisions : {1U, 3U, 5U})
      check(degree, subdivisions, degree + 2);
}
