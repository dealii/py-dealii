#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/work_stream.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/precondition.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparse_matrix.h>
#include <deal.II/numerics/derivative_approximation.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

using namespace dealii;

namespace
{
  using Dofs = DoFHandler<2>;
  using Cell = Dofs::active_cell_iterator;
  using Index = types::global_dof_index;
  namespace fs = std::filesystem;

  Tensor<1, 2> velocity(const Point<2> &point)
  {
    return Tensor<1, 2>({2., 1. + 0.8 * std::sin(8. * std::numbers::pi * point[0])});
  }

  double source(const Point<2> &point)
  {
    return point.distance_square(Point<2>(-0.75, -0.75)) < 0.01 ? 10. : 0.;
  }

  double inflow(const Point<2> &point)
  {
    const auto r2 = point.norm_square();
    return std::exp(5. * (1. - r2)) * std::sin(16. * std::numbers::pi * r2);
  }

  struct Scratch
  {
    explicit Scratch(const FiniteElement<2> &fe)
      : cell(fe, QGauss<2>(6), update_values | update_gradients | update_quadrature_points |
                              update_JxW_values)
      , face(fe, QGauss<1>(6), update_values | update_quadrature_points |
                              update_normal_vectors | update_JxW_values)
    {}

    Scratch(const Scratch &other) : Scratch(other.cell.get_fe()) {}

    FEValues<2> cell;
    FEFaceValues<2> face;
  };

  struct Contribution
  {
    explicit Contribution(const unsigned int n) : matrix(n, n), rhs(n), indices(n) {}
    FullMatrix<double> matrix;
    Vector<double> rhs;
    std::vector<Index> indices;
  };

  void assemble(const Dofs &dofs, const AffineConstraints<double> &constraints,
                SparseMatrix<double> &matrix, Vector<double> &rhs)
  {
    const auto &fe = dofs.get_fe();
    const auto n = fe.n_dofs_per_cell();
    const auto worker = [&](const Cell &cell, Scratch &scratch, Contribution &out) {
      out.matrix = 0.;
      out.rhs = 0.;
      cell->get_dof_indices(out.indices);
      auto &dv = scratch.cell;
      dv.reinit(cell);
      const double scale = 0.1 * cell->diameter();
      std::vector<double> along(n), test(n);
      for (const auto q : dv.quadrature_point_indices())
        {
          const auto &point = dv.quadrature_point(q);
          const auto beta = velocity(point);
          const auto forcing = source(point);
          for (unsigned int i = 0; i < n; ++i)
            {
              along[i] = beta * dv.shape_grad(i, q);
              test[i] = (dv.shape_value(i, q) + scale * along[i]) * dv.JxW(q);
            }
          for (unsigned int i = 0; i < n; ++i)
            {
              out.rhs[i] += test[i] * forcing;
              for (unsigned int j = 0; j < n; ++j)
                out.matrix(i, j) += test[i] * along[j];
            }
        }

      auto &fv = scratch.face;
      for (const auto f : cell->face_indices())
        if (cell->at_boundary(f))
          {
            fv.reinit(cell, f);
            for (const auto q : fv.quadrature_point_indices())
              {
                const auto &point = fv.quadrature_point(q);
                const auto speed = velocity(point) * fv.normal_vector(q);
                if (speed >= 0.)
                  continue;
                const auto enforced = inflow(point);
                for (unsigned int i = 0; i < n; ++i)
                  {
                    const auto test_face = -speed * fv.shape_value(i, q) * fv.JxW(q);
                    out.rhs[i] += test_face * enforced;
                    for (unsigned int j = 0; j < n; ++j)
                      out.matrix(i, j) += test_face * fv.shape_value(j, q);
                  }
              }
          }
    };
    const auto copier = [&](const Contribution &local) {
      constraints.distribute_local_to_global(local.matrix, local.rhs, local.indices,
                                             matrix, rhs, true);
    };
    WorkStream::run(Cell(dofs.begin_active()), Cell(dofs.end()), worker, copier,
                    Scratch(fe), Contribution(n));
  }

  // Reconstruct the original Step-9 indicator from the differences of scalar
  // values at adjacent cell midpoints. Convert to float only after scaling.
  Vector<float> original_indicator(const Dofs &dofs, const Vector<double> &field)
  {
    const auto count = dofs.get_triangulation().n_active_cells();
    Vector<float> indicator(count);
    Vector<double> sampled(count);
    FEValues<2> sampler(dofs.get_fe(), QMidpoint<2>(), update_values);
    std::vector<double> point_value(1);
    for (const auto &cell : dofs.active_cell_iterators())
      {
        sampler.reinit(cell);
        sampler.get_function_values(field, point_value);
        sampled[cell->active_cell_index()] = point_value[0];
      }

    for (const auto &cell : dofs.active_cell_iterators())
      {
        const auto i = cell->active_cell_index();
        const auto center = cell->center();
        Tensor<2, 2> metric;
        Tensor<1, 2> directional_data;
        const auto accumulate = [&](const auto &neighbor) {
          const auto delta = neighbor->center() - center;
          const auto distance = delta.norm();
          const auto direction = delta / distance;
          metric += outer_product(direction, direction);
          directional_data += ((sampled[neighbor->active_cell_index()] - sampled[i]) / distance) *
                              direction;
        };
        for (const auto f : cell->face_indices())
          if (!cell->at_boundary(f))
            {
              const auto neighbor = cell->neighbor(f);
              if (neighbor->is_active())
                accumulate(neighbor);
              else
                for (unsigned int subface = 0; subface < cell->face(f)->n_children(); ++subface)
                  accumulate(cell->neighbor_child_on_subface(f, subface));
            }
        const auto gradient = invert(metric) * directional_data;
        const auto diameter = cell->diameter();
        indicator[i] = static_cast<float>(diameter * diameter * gradient.norm());
      }
    return indicator;
  }

  using Marks = std::map<unsigned int, std::map<std::string, char>>;

  Marks read_marks(const fs::path &path)
  {
    std::ifstream input(path);
    if (!input)
      throw std::runtime_error("cannot open the matched-mesh marking file");
    Marks replay;
    unsigned int cycle;
    std::string cell_id;
    char mark;
    while (input >> cycle >> cell_id >> mark)
      if ((mark != 'R' && mark != 'C') || !replay[cycle].emplace(cell_id, mark).second)
        throw std::runtime_error("invalid or duplicate matched-mesh marking");
    if (!input.eof())
      throw std::runtime_error("cannot read the matched-mesh marking file");
    return replay;
  }

  std::ofstream output(const fs::path &path)
  {
    std::ofstream stream(path);
    if (!stream)
      throw std::runtime_error("cannot write Step-9 reference output");
    stream << std::setprecision(17);
    return stream;
  }

  void run(const unsigned int cycles, const fs::path &directory, const Marks &replay,
           const bool write_matrix)
  {
    Triangulation<2> mesh;
    GridGenerator::hyper_cube(mesh, -1., 1.);
    mesh.refine_global(3);
    const FE_Q<2> fe(5);
    Dofs dofs(mesh);
    for (unsigned int cycle = 0; cycle < cycles; ++cycle)
      {
        dofs.distribute_dofs(fe);
        const auto size = dofs.n_dofs();
        AffineConstraints<double> constraints;
        DoFTools::make_hanging_node_constraints(dofs, constraints);
        constraints.close();
        DynamicSparsityPattern pattern(size, size);
        DoFTools::make_sparsity_pattern(dofs, pattern, constraints, false);
        SparsityPattern sparsity;
        sparsity.copy_from(pattern);
        SparseMatrix<double> matrix(sparsity);
        Vector<double> rhs(size), solution(size), residual(size);
        assemble(dofs, constraints, matrix, rhs);

        const double target = 1e-10 * rhs.l2_norm();
        SolverControl control(std::max<Index>(1000, size / 10), target);
        SolverGMRES<Vector<double>>::AdditionalData solver_data;
        solver_data.use_default_residual = false;
        SolverGMRES<Vector<double>> solver(control, solver_data);
        PreconditionJacobi<SparseMatrix<double>> jacobi;
        jacobi.initialize(matrix, 1.);
        solver.solve(matrix, solution, rhs, jacobi);
        matrix.vmult(residual, solution);
        residual -= rhs;
        const auto residual_norm = residual.l2_norm();
        constraints.distribute(solution);

        auto folder = directory / std::to_string(cycle);
        fs::create_directories(folder);
        output(folder / "cycle.txt") << mesh.n_active_cells() << ' ' << size << ' '
                                     << constraints.n_constraints() << ' ' << control.last_step()
                                     << ' ' << target << ' ' << residual_norm << '\n';
        if (write_matrix)
          {
            auto entries = output(folder / "matrix.txt");
            for (const auto &entry : matrix)
              entries << entry.row() << ' ' << entry.column() << ' ' << entry.value() << '\n';
          }
        Vector<double> probe(size), action(size);
        for (Index i = 0; i < size; ++i)
          probe[i] = std::sin(0.017 * i) + std::cos(0.031 * i);
        matrix.vmult(action, probe);
        auto vectors = output(folder / "vectors.txt");
        for (Index i = 0; i < size; ++i)
          vectors << rhs[i] << ' ' << solution[i] << ' ' << action[i] << '\n';

        const auto scaled = original_indicator(dofs, solution);
        Vector<float> unscaled(mesh.n_active_cells());
        DerivativeApproximation::approximate_gradient(dofs, solution, unscaled);
        if (cycle + 1 < cycles)
          GridRefinement::refine_and_coarsen_fixed_number(mesh, scaled, 0.30, 0.03);
        auto cells = output(folder / "cells.txt");
        const std::map<std::string, char> none;
        const auto &marks = cycle + 1 < cycles ? replay.at(cycle) : none;
        std::size_t replay_count = 0;
        for (const auto &cell : mesh.active_cell_iterators())
          {
            const auto id = cell->id().to_string();
            const auto i = cell->active_cell_index();
            const auto h = cell->diameter();
            const char original = cell->refine_flag_set() ? 'R' :
                                  cell->coarsen_flag_set() ? 'C' : '-';
            cells << id << ' ' << scaled[i] << ' '
                  << static_cast<double>(unscaled[i]) * (h * h) << ' ' << original << '\n';
            if (cycle + 1 == cycles)
              continue;
            cell->clear_refine_flag();
            cell->clear_coarsen_flag();
            const auto chosen = marks.find(id);
            if (chosen != marks.end())
              {
                ++replay_count;
                if (chosen->second == 'R')
                  cell->set_refine_flag();
                else
                  cell->set_coarsen_flag();
              }
          }
        if (replay_count != marks.size())
          throw std::runtime_error("matched-mesh marking names an inactive cell");
        if (cycle + 1 < cycles)
          mesh.execute_coarsening_and_refinement();
      }
  }
}

int main(int argc, char **argv)
{
  try
    {
      deal_II_exceptions::disable_abort_on_exception();
      if (argc != 5)
        throw std::invalid_argument("usage: step9_reference CYCLES DIR MARKS compact|full");
      const auto cycles = std::stoul(argv[1]);
      const std::string mode = argv[4];
      if ((cycles != 3 && cycles != 10) || (mode != "compact" && mode != "full"))
        throw std::invalid_argument("expected the three- or ten-solve verification profile");
      run(cycles, argv[2], read_marks(argv[3]), mode == "compact");
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
