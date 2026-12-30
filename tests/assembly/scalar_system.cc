#include "assembly/boundary_constraints.h"
#include "assembly/scalar_system.h"
#include "discretization/native_types.h"
#include "linear/serial_system.h"

#include <deal.II/base/function_lib.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/mapping_q.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <iostream>
#include <memory>

namespace
{
  using namespace dealii;
  using namespace py_dealii::assembly;

  void
  compare(const double actual, const double expected, const char *entry)
  {
    if (!(std::abs(actual - expected) < 1e-12))
      throw std::runtime_error(std::string(entry) + " mismatch: expected " +
                               std::to_string(expected) + ", got " +
                               std::to_string(actual));
  }

  class BoundaryValues : public Function<2>
  {
  public:
    double
    value(const Point<2> &point, const unsigned int = 0) const override
    {
      return 1 + point[0] + 2 * point[1];
    }
  };

  template <int dim>
  void
  check_curved_boundary()
  {
    Triangulation<dim> mesh;
    GridGenerator::hyper_ball(mesh);
    const FE_Q<dim> element(2);
    DoFHandler<dim> dofs(mesh);
    dofs.distribute_dofs(element);
    const MappingQ<dim> curved(2);
    const MappingQ1<dim> linear;
    BoundaryEvaluator<dim> radius_squared = [](const auto &point) {
      double result = 0;
      for (const double coordinate : point)
        result += coordinate * coordinate;
      return result;
    };
    const BoundaryConditions<dim> conditions{{std::nullopt, radius_squared}};
    const auto curved_constraints = make_boundary_constraints(dofs, curved, conditions);
    const auto linear_constraints = make_boundary_constraints(dofs, linear, conditions);
    bool distinct_mapping_values = false;
    for (const auto &line : curved_constraints.get_lines())
      {
        compare(line.inhomogeneity, 1., "curved boundary radius squared");
        if (linear_constraints.get_inhomogeneity(line.index) < 0.99)
          distinct_mapping_values = true;
      }
    if (!distinct_mapping_values)
      throw std::runtime_error("The fixture must distinguish curved and linear support points");
  }

  void
  check_disk(const std::array<double, 2> &coordinates, const double radius)
  {
    py_dealii::Mesh mesh;
    mesh.hyper_ball(coordinates, radius);
    const Point<2> center(coordinates[0], coordinates[1]);
    Triangulation<2> reference;
    GridGenerator::hyper_ball(reference, center, radius);
    for (unsigned int step = 0; step < 2; ++step)
      {
        compare(mesh.native().n_active_cells(), reference.n_active_cells(), "disk cell count");
        unsigned int boundary_faces = 0;
        for (const auto &cell : mesh.native().active_cell_iterators())
          for (const auto &face : cell->face_iterators())
            if (face->at_boundary())
              {
                ++boundary_faces;
                compare(face->boundary_id(), 0, "disk boundary ID");
                for (const auto vertex : face->vertex_indices())
                  compare(face->vertex(vertex).distance(center), radius, "disk boundary radius");
              }
        compare(boundary_faces, 4 * (1u << step), "disk boundary face count");
        if (step == 0)
          {
            mesh.refine_global(1);
            reference.refine_global(1);
          }
      }
  }

  void
  check_coarsening()
  {
    py_dealii::Mesh mesh;
    mesh.generate_unit_square(2, 2, false);
    for (unsigned int cycle = 0; cycle < 2; ++cycle)
      {
        mesh.native().begin_active()->set_refine_flag();
        mesh.note_flags_change();
        // Execute can prepare the marked cells itself.
        mesh.execute_coarsening_and_refinement();
        compare(mesh.native().n_active_cells(), 7, "refined cell count");

        for (const auto &cell : mesh.native().active_cell_iterators())
          if (cell->level() > 0)
            {
              cell->set_coarsen_flag();
              mesh.note_flags_change();
              break;
            }
        const auto generation = mesh.generation();
        const auto before_smoothing = mesh.marking_generation();
        if (!mesh.prepare_coarsening_and_refinement() ||
            mesh.marking_generation() == before_smoothing)
          throw std::runtime_error("Preparation must clear incomplete coarsening marks");
        compare(mesh.generation(), generation, "generation during preparation");
        mesh.execute_coarsening_and_refinement();
        compare(mesh.native().n_active_cells(), 7, "incomplete coarsening");

        for (const auto &cell : mesh.native().active_cell_iterators())
          if (cell->level() > 0)
            {
              cell->set_coarsen_flag();
              mesh.note_flags_change();
            }
        mesh.prepare_coarsening_and_refinement();
        mesh.execute_coarsening_and_refinement();
        compare(mesh.native().n_active_cells(), 4, "complete coarsening");
      }
  }

  void
  check_system(const unsigned int degree)
  {
    auto mesh = std::make_shared<py_dealii::Mesh>();
    mesh->generate_unit_square(2, 2, false);
    auto element = std::make_shared<FE_Q<2>>(degree);
    py_dealii::DofLayout layout(mesh);
    layout.distribute_dofs(element);
    const auto original_dofs = layout.native().n_dofs();
    const auto generation = mesh->generation();
    // One refined corner creates hanging nodes on its two interior edges.
    mesh->native().begin_active()->set_refine_flag();
    mesh->note_flags_change();
    mesh->prepare_coarsening_and_refinement();
    compare(mesh->generation(), generation, "generation of marked mesh");
    compare(layout.native().n_dofs(), original_dofs, "layout during preparation");
    mesh->execute_coarsening_and_refinement();
    bool stale = false;
    try
      {
        layout.native();
      }
    catch (const std::invalid_argument &)
      {
        stale = true;
      }
    if (!stale)
      throw std::runtime_error("Adaptation must invalidate the old DoF layout");

    const MappingQ1<2> mapping;
    const QGauss<2>    quadrature(degree + 1);
    layout.distribute_dofs(element);
    const auto &dofs = layout.native();
    const auto n = dofs.n_dofs();

    AffineConstraints<double> constraints;
    DoFTools::make_hanging_node_constraints(dofs, constraints);
    if (constraints.n_constraints() == 0)
      throw std::runtime_error("The fixture must exercise hanging nodes");
    VectorTools::interpolate_boundary_values(mapping, dofs, 0,
                                            BoundaryValues{}, constraints);
    constraints.close();

    DynamicSparsityPattern dynamic_pattern(n, n);
    DoFTools::make_sparsity_pattern(dofs, dynamic_pattern, constraints, false);
    SparsityPattern pattern;
    pattern.copy_from(dynamic_pattern);
    SparseMatrix<double> matrix(pattern);
    Vector<double>       rhs;
    const std::vector<ScalarSlot> gradients{ScalarSlot::dx, ScalarSlot::dy};
    unsigned int                  prepared_cells = 0;
    assemble_scalar_system(dofs,
                           mapping,
                           quadrature,
                           constraints,
                           {2, gradients, gradients},
                           {1, {ScalarSlot::value}, {}},
                           update_quadrature_points,
                           [&](const auto &, const auto &) { ++prepared_cells; },
                           [](const auto, double *out) {
                             out[0] = out[3] = 1;
                             out[1] = out[2] = 0;
                             return 0;
                           },
                           [&](const auto q, double *out) {
                             // Only the matrix contributes to the correction
                             // of this homogeneous Laplace right-hand side.
                             out[0] = 0;
                             return 0;
                           },
                           matrix,
                           rhs);
    compare(prepared_cells, mesh->native().n_active_cells(), "prepared-cell count");
    compare(matrix.m(), n, "full-size matrix rows");
    compare(rhs.size(), n, "full-size vector entries");

    // Assemble the unconstrained matrix by direct FEValues loops.
    FullMatrix<double> raw(n, n);
    FEValues<2>        values(mapping, *element, quadrature,
                              update_gradients | update_JxW_values);
    std::vector<types::global_dof_index> indices(element->n_dofs_per_cell());
    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        cell->get_dof_indices(indices);
        for (const auto q : values.quadrature_point_indices())
          for (unsigned int i = 0; i < indices.size(); ++i)
            for (unsigned int j = 0; j < indices.size(); ++j)
              raw(indices[i], indices[j]) += values.JxW(q) *
                (values.shape_grad(i, q) * values.shape_grad(j, q));
      }

    // Build the injection C by distributing each free basis vector and
    // subtracting the vector g of prescribed data. Compare the free entries
    // against C^T A C and -C^T A g without using the runtime's scatter path.
    Vector<double> lifting(n), applied_lifting(n);
    constraints.distribute(lifting);
    raw.vmult(applied_lifting, lifting);
    std::vector<types::global_dof_index> free;
    std::vector<Vector<double>>          directions;
    for (types::global_dof_index i = 0; i < n; ++i)
      if (!constraints.is_constrained(i))
        {
          free.push_back(i);
          Vector<double> direction(n);
          direction(i) = 1;
          constraints.distribute(direction);
          direction -= lifting;
          directions.push_back(std::move(direction));
        }
    if (free.empty())
      throw std::runtime_error("The fixture needs free degrees of freedom");

    Vector<double> applied(n);
    for (std::size_t j = 0; j < free.size(); ++j)
      {
        raw.vmult(applied, directions[j]);
        for (std::size_t i = 0; i < free.size(); ++i)
          compare(matrix.el(free[i], free[j]), directions[i] * applied,
                  "constrained matrix");
        compare(rhs(free[j]), -(directions[j] * applied_lifting),
                "inhomogeneous lifting");
      }

    Vector<double> solution;
    py_dealii::linear::solve_serial(matrix, rhs, constraints, "gmres", solution);
    std::vector<Point<2>> points;
    DoFTools::map_dofs_to_support_points(mapping, dofs, points);
    for (types::global_dof_index i = 0; i < n; ++i)
      compare(solution(i), BoundaryValues{}.value(points[i]), "adaptive affine solution");
  }
} // namespace

int
main()
{
  try
    {
      check_disk({0, 0}, 1);
      check_disk({2.5, -1.25}, 0.4);
      check_coarsening();
      check_curved_boundary<2>();
      check_curved_boundary<3>();
      check_system(1);
      check_system(2);
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << '\n';
      return 1;
    }
}
