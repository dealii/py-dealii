#include <deal.II/base/function_lib.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/matrix_creator.h>
#include <deal.II/numerics/solution_transfer.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace
{
  using namespace dealii;

  class Polynomial : public Function<2>
  {
  public:
    Polynomial(bool quadratic, bool jump = false)
      : quadratic(quadratic)
      , jump(jump)
    {}

    double
    value(const Point<2> &point, const unsigned int) const override
    {
      const auto x = point[0], y = point[1];
      return 1. + x + 2. * y + (quadratic ? x * x + x * y + 2. * y * y : 0.) +
             (jump ? std::abs(x - 1.) : 0.);
    }

  private:
    const bool quadratic;
    const bool jump;
  };

  void
  make_mesh(Triangulation<2> &mesh)
  {
    GridGenerator::subdivided_hyper_rectangle_with_simplices(
      mesh, {2, 1}, Point<2>(0., 0.), Point<2>(2., 1.), true);
  }

  Vector<double>
  solve(const DoFHandler<2> &dofs, const Mapping<2> &mapping)
  {
    AffineConstraints<double> constraints;
    DoFTools::make_hanging_node_constraints(dofs, constraints);
    for (const auto id : dofs.get_triangulation().get_boundary_ids())
      VectorTools::interpolate_boundary_values(mapping, dofs, id, Polynomial(true), constraints);
    constraints.close();

    DynamicSparsityPattern pattern(dofs.n_dofs());
    DoFTools::make_sparsity_pattern(dofs, pattern, constraints, false);
    SparsityPattern sparsity;
    sparsity.copy_from(pattern);
    SparseMatrix<double> matrix(sparsity);
    Vector<double> rhs(dofs.n_dofs()), solution(dofs.n_dofs());
    MatrixCreator::create_laplace_matrix(mapping, dofs, QGaussSimplex<2>(3), matrix,
                                         Functions::ConstantFunction<2>(-6.), rhs,
                                         static_cast<const Function<2> *>(nullptr), constraints);
    SolverControl control(100, 1e-13);
    SolverCG<Vector<double>>(control).solve(matrix, solution, rhs, PreconditionIdentity());
    constraints.distribute(solution);
    return solution;
  }

  double
  exact_kelly(const DoFHandler<2>::active_cell_iterator &cell)
  {
    // The only nonzero normal-gradient jump has magnitude 2 on x=1.
    double interface_length = 0.;
    for (const auto &face : cell->face_iterators())
      if (face->vertex(0)[0] == 1. && face->vertex(1)[0] == 1.)
        interface_length += face->measure();
    return std::sqrt(cell->diameter() * (4. * interface_length) / 24.);
  }

  void
  check_faces(const DoFHandler<2> &dofs, const Mapping<2> &mapping)
  {
    const auto flags = update_quadrature_points | update_normal_vectors | update_JxW_values;
    FEFaceValues<2> face_values(mapping, dofs.get_fe(), QGauss<1>(3), flags);
    FESubfaceValues<2> subface_values(mapping, dofs.get_fe(), QGauss<1>(3), flags);
    for (const auto &cell : dofs.active_cell_iterators())
      {
        const auto a = cell->vertex(1) - cell->vertex(0);
        const auto b = cell->vertex(2) - cell->vertex(0);
        if (a[0] * b[1] - a[1] * b[0] <= 0.)
          throw std::runtime_error("nonpositive triangle orientation");
        for (const auto f : cell->face_indices())
          if (!cell->at_boundary(f) && cell->neighbor_is_coarser(f))
            {
              const auto [coarse_face, child] = cell->neighbor_of_coarser_neighbor(f);
              const auto coarse = cell->neighbor(f);
              if (coarse->neighbor_child_on_subface(coarse_face, child) != cell)
                throw std::runtime_error("wrong neighbor on triangle subface");
              subface_values.reinit(coarse, coarse_face, child);
              face_values.reinit(cell, f);
              for (const auto q : face_values.quadrature_point_indices())
                {
                  // Compare by physical point to account for edge orientation.
                  const auto point = face_values.quadrature_point(q);
                  bool matched = false;
                  for (const auto s : subface_values.quadrature_point_indices())
                    if (point.distance(subface_values.quadrature_point(s)) < 1e-12)
                      {
                        matched = true;
                        if ((face_values.normal_vector(q) + subface_values.normal_vector(s)).norm() > 1e-12 ||
                            std::abs(face_values.JxW(q) - subface_values.JxW(s)) > 1e-12)
                          throw std::runtime_error("triangle subface normal or weight mismatch");
                      }
                  if (!matched)
                    throw std::runtime_error("triangle subface point mismatch");
                }
            }
      }
  }

  void
  write_values(const Vector<double> &values)
  {
    for (const auto value : values)
      std::cout << value << ' ';
    std::cout << '\n';
  }

  void
  run(const unsigned int degree)
  {
    Triangulation<2> mesh;
    make_mesh(mesh);
    const auto &mapping = get_default_linear_mapping(mesh);
    const FE_SimplexP<2> element(degree);
    DoFHandler<2> dofs(mesh);
    dofs.distribute_dofs(element);
    Vector<double> transferred;

    for (unsigned int cycle = 0; cycle < 3; ++cycle)
      {
        AffineConstraints<double> hanging;
        DoFTools::make_hanging_node_constraints(dofs, hanging);
        hanging.close();
        check_faces(dofs, mapping);
        auto solution = solve(dofs, mapping);
        Vector<double> error(mesh.n_active_cells());
        VectorTools::integrate_difference(mapping, dofs, solution, Polynomial(true),
                                          error, QGaussSimplex<2>(4), VectorTools::L2_norm);

        Vector<double> jump(dofs.n_dofs());
        VectorTools::interpolate(mapping, dofs, Polynomial(degree == 2, true), jump);
        hanging.distribute(jump);
        Vector<float> eta(mesh.n_active_cells());
        KellyErrorEstimator<2>::estimate(mapping, dofs, QGauss<1>(3), {}, jump, eta);

        Vector<double> criteria(mesh.n_active_cells());
        for (const auto &cell : dofs.active_cell_iterators())
          criteria[cell->active_cell_index()] =
            1. / (1. + cell->center().distance(Point<2>(1., .2)));
        if (cycle == 0)
          GridRefinement::refine_and_coarsen_fixed_number(mesh, criteria,
                                                          1.5 / mesh.n_active_cells(), 0.);
        else if (cycle == 1)
          GridRefinement::refine_and_coarsen_fixed_fraction(mesh, criteria, .2, 0.);

        std::cout << degree << ' ' << cycle << ' ' << mesh.n_active_cells() << ' '
                  << hanging.n_constraints() << ' ' << error.l2_norm() << '\n';
        write_values(solution);
        write_values(transferred);
        for (const auto &cell : dofs.active_cell_iterators())
          {
            const double indicator = eta[cell->active_cell_index()];
            const double expected = exact_kelly(cell);
            if (std::abs(indicator - expected) > 2e-7 * expected + 1e-12)
              throw std::runtime_error("Kelly indicator disagrees with the analytic jump");
            std::cout << cell->id().to_string() << ' ' << indicator << ' '
                      << bool(cell->refine_flag_set()) << '\n';
          }
        if (cycle == 2)
          break;

        Vector<double> source(dofs.n_dofs());
        VectorTools::interpolate(mapping, dofs, Polynomial(degree == 2), source);
        mesh.prepare_coarsening_and_refinement();
        dealii::SolutionTransfer<2> transfer(dofs);
        transfer.prepare_for_coarsening_and_refinement(source);
        mesh.execute_coarsening_and_refinement();
        dofs.distribute_dofs(element);
        transferred.reinit(dofs.n_dofs());
        transfer.interpolate(transferred);

        AffineConstraints<double> constraints;
        DoFTools::make_hanging_node_constraints(dofs, constraints);
        if (cycle == 1)
          VectorTools::interpolate_boundary_values(mapping, dofs, 2,
                                                    Functions::ConstantFunction<2>(7.), constraints);
        constraints.close();
        constraints.distribute(transferred);
      }
  }
}

int
main(int argc, char **argv)
{
  deal_II_exceptions::disable_abort_on_exception();
  if (argc == 2 && std::string_view(argv[1]) == "--coarsen")
    {
      // Reproducer for ImplementationMixedMesh::coarsening_allowed.
      Triangulation<2> mesh;
      make_mesh(mesh);
      mesh.refine_global(1);
      for (const auto &cell : mesh.active_cell_iterators())
        cell->set_coarsen_flag();
      try
        {
          mesh.prepare_coarsening_and_refinement();
          mesh.execute_coarsening_and_refinement();
        }
      catch (const std::exception &error)
        {
          std::cerr << error.what();
          return 1;
        }
      return 0;
    }

  std::cout << std::setprecision(17);
  for (const auto degree : {1U, 2U})
    run(degree);
}
