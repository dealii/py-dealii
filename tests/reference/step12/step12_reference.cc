// Independent serial oracle for the upwind DG problem in deal.II step-12.
#include <deal.II/numerics/derivative_approximation.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_dgq.h>
#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition_block.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/meshworker/mesh_loop.h>

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string_view>

namespace
{
  using namespace dealii;

  constexpr unsigned int dim = 2;
  constexpr unsigned int basis_size = 100;
  constexpr unsigned int maximum_iterations = 1000;
  constexpr double relative_tolerance = 1.e-6;
  using Cell = DoFHandler<dim>::active_cell_iterator;
  using Indices = std::vector<types::global_dof_index>;

  Tensor<1, dim>
  wind(const Point<dim> &point)
  {
    Tensor<1, dim> value;
    value[0] = -point[1];
    value[1] = point[0];
    const double radius = value.norm();
    if (radius > 1.e-10)
      value /= radius;
    return value;
  }

  struct Scratch
  {
    Scratch(const Mapping<dim> &map, const FiniteElement<dim> &element)
      : cell(map, element, QGauss<dim>(2),
             update_values | update_gradients | update_quadrature_points | update_JxW_values)
      , face(map, element, QGauss<dim - 1>(2),
             update_values | update_normal_vectors | update_quadrature_points | update_JxW_values)
    {}

    Scratch(const Scratch &other)
      : Scratch(other.cell.get_mapping(), other.cell.get_fe())
    {}

    FEValues<dim> cell;
    FEInterfaceValues<dim> face;
  };

  struct FaceContribution
  {
    Indices indices;
    FullMatrix<double> matrix;
  };

  struct Contributions
  {
    Indices indices;
    FullMatrix<double> matrix;
    Vector<double> rhs;
    std::vector<FaceContribution> faces;
  };

  void
  assemble(const DoFHandler<dim> &dofs, const Mapping<dim> &map,
           SparseMatrix<double> &matrix, Vector<double> &rhs)
  {
    const auto block = dofs.get_fe().n_dofs_per_cell();
    const auto volume = [block](const Cell &cell, Scratch &scratch, Contributions &out) {
      auto &values = scratch.cell;
      values.reinit(cell);
      out.indices.resize(block);
      cell->get_dof_indices(out.indices);
      out.matrix.reinit(block, block);
      out.rhs.reinit(block);
      out.faces.clear();
      for (const auto q : values.quadrature_point_indices())
        {
          const auto beta = wind(values.quadrature_point(q));
          for (unsigned int i = 0; i < block; ++i)
            for (unsigned int j = 0; j < block; ++j)
              out.matrix(i, j) -= (beta * values.shape_grad(i, q)) *
                                  values.shape_value(j, q) * values.JxW(q);
        }
    };
    const auto boundary = [block](const Cell &cell, const unsigned int face,
                                  Scratch &scratch, Contributions &out) {
      scratch.face.reinit(cell, face);
      const auto &values = scratch.face.get_fe_face_values(0);
      for (const auto q : values.quadrature_point_indices())
        {
          const auto point = values.quadrature_point(q);
          const double speed = wind(point) * values.normal_vector(q);
          const double weight = speed * values.JxW(q);
          if (speed > 0.)
            {
              for (unsigned int i = 0; i < block; ++i)
                for (unsigned int j = 0; j < block; ++j)
                  out.matrix(i, j) += weight * values.shape_value(i, q) * values.shape_value(j, q);
            }
          else if (point[0] < .5)
            {
              for (unsigned int i = 0; i < block; ++i)
                out.rhs(i) -= weight * values.shape_value(i, q);
            }
        }
    };
    const auto interior = [](const Cell &cell, const unsigned int face,
                             const unsigned int subface, const Cell &neighbor,
                             const unsigned int neighbor_face, const unsigned int neighbor_subface,
                             Scratch &scratch, Contributions &out) {
      auto &values = scratch.face;
      values.reinit(cell, face, subface, neighbor, neighbor_face, neighbor_subface);
      auto &entry = out.faces.emplace_back();
      entry.indices = values.get_interface_dof_indices();
      entry.matrix.reinit(entry.indices.size(), entry.indices.size());
      for (const auto q : values.quadrature_point_indices())
        {
          const double speed = wind(values.quadrature_point(q)) * values.get_normal_vectors()[q];
          const double weight = speed * values.JxW(q);
          for (unsigned int i = 0; i < entry.indices.size(); ++i)
            for (unsigned int j = 0; j < entry.indices.size(); ++j)
              entry.matrix(i, j) += weight * values.jump_in_shape_values(i, q) *
                                    values.shape_value(speed > 0., j, q);
        }
    };
    const AffineConstraints<double> unconstrained;
    const auto scatter = [&](const Contributions &out) {
      unconstrained.distribute_local_to_global(out.matrix, out.rhs, out.indices, matrix, rhs);
      for (const auto &entry : out.faces)
        unconstrained.distribute_local_to_global(entry.matrix, entry.indices, matrix);
    };
    MeshWorker::mesh_loop(dofs.begin_active(), dofs.end(), volume, scatter,
                          Scratch(map, dofs.get_fe()), Contributions(),
                          MeshWorker::assemble_own_cells | MeshWorker::assemble_boundary_faces |
                          MeshWorker::assemble_own_interior_faces_once, boundary, interior);
  }

  void
  run(const unsigned int cycles)
  {
    Triangulation<dim> mesh;
    GridGenerator::hyper_cube(mesh);
    mesh.refine_global(3);
    const MappingQ1<dim> map;
    const FE_DGQ<dim> element(1);
    DoFHandler<dim> dofs(mesh);
    FEValues<dim> samples(map, element, QGauss<dim>(2), update_values);

    for (unsigned int cycle = 0; cycle < cycles; ++cycle)
      {
        dofs.distribute_dofs(element);
        DynamicSparsityPattern flux(dofs.n_dofs());
        DoFTools::make_flux_sparsity_pattern(dofs, flux);
        SparsityPattern pattern;
        pattern.copy_from(flux);
        SparseMatrix<double> matrix(pattern);
        Vector<double> rhs(dofs.n_dofs()), solution(dofs.n_dofs()), residual(dofs.n_dofs());
        assemble(dofs, map, matrix, rhs);

        SolverControl control(maximum_iterations, relative_tolerance * rhs.l2_norm());
        SolverGMRES<Vector<double>>::AdditionalData data;
        data.max_basis_size = basis_size;
        SolverGMRES<Vector<double>> solver(control, data);
        PreconditionBlockSSOR<SparseMatrix<double>> preconditioner;
        const auto block = element.n_dofs_per_cell();
        preconditioner.initialize(matrix, block);
        solver.solve(matrix, solution, rhs, preconditioner);
        const double true_residual = matrix.residual(residual, solution, rhs);

        Vector<float> eta(mesh.n_active_cells());
        DerivativeApproximation::approximate_gradient(map, dofs, solution, eta);
        std::cout << "cycle\t" << cycle << '\t' << mesh.n_active_cells() << '\t'
                  << dofs.n_dofs() << '\t' << control.last_step() << '\t'
                  << rhs.l2_norm() << '\t' << true_residual << '\t'
                  << block << '\t' << data.max_basis_size << '\n';
        Indices ids(block);
        std::vector<double> values(samples.n_quadrature_points);
        for (const auto &cell : dofs.active_cell_iterators())
          {
            const auto index = cell->active_cell_index();
            const auto diameter = cell->diameter();
            eta(index) *= diameter * diameter;
            cell->get_dof_indices(ids);
            samples.reinit(cell);
            samples.get_function_values(solution, values);
            const auto [low, high] = std::minmax_element(values.begin(), values.end());
            std::cout << "cell\t" << cell->id().to_string() << '\t' << eta(index) << '\t'
                      << *low << '\t' << *high;
            for (const auto i : ids)
              std::cout << '\t' << solution(i);
            std::cout << '\n';
          }
        if (cycle + 1 < cycles)
          {
            GridRefinement::refine_and_coarsen_fixed_number(mesh, eta, .30, .10);
            mesh.execute_coarsening_and_refinement();
          }
      }
  }
}

int
main(int argc, char **argv)
{
  const bool full = argc == 2 && std::string_view(argv[1]) == "--full";
  if (argc != 1 && !full)
    return 2;
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  run(full ? 6 : 3);
}
