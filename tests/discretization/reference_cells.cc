#include <deal.II/base/function_lib.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/vector_tools_boundary.h>

#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>

namespace
{
  void
  print_mixed_fesystem()
  {
    using namespace dealii;
    Triangulation<2> tria;
    GridGenerator::hyper_cube(tria, 0., 1.);
    const FESystem<2> element(FE_Q<2>(2), 2, FE_Q<2>(1), 1);
    DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);
    std::cout << element.n_components() << ' ' << element.n_dofs_per_cell()
              << ' ' << dofs.n_dofs() << '\n';
    std::vector<types::global_dof_index> indices(element.n_dofs_per_cell());
    dofs.begin_active()->get_dof_indices(indices);
    for (unsigned int i = 0; i < indices.size(); ++i)
      {
        const auto [component, local] = element.system_to_component_index(i);
        std::cout << indices[i] << ' ' << component << ' ' << local << '\n';
      }
  }

  void
  print_cuthill_mckee_cells()
  {
    dealii::Triangulation<2> tria;
    dealii::GridGenerator::subdivided_hyper_rectangle(
      tria, {2, 3}, dealii::Point<2>(1, 2), dealii::Point<2>(3, 5), true);
    dealii::FE_Q<2> element(2);
    dealii::DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);

    using Index = dealii::types::global_dof_index;
    std::cout << sizeof(Index) << '\n';
    std::vector<Index> indices(element.n_dofs_per_cell());
    for (unsigned int pass = 0; pass <= 2; ++pass)
      {
        if (pass > 0)
          dealii::DoFRenumbering::Cuthill_McKee(dofs);
        for (const auto &cell : dofs.active_cell_iterators())
          {
            cell->get_dof_indices(indices);
            for (const auto i : indices)
              std::cout << i << ' ';
            std::cout << '\n';
          }
      }
  }

  class RadiusSquared : public dealii::Function<2>
  {
  public:
    double
    value(const dealii::Point<2> &point, const unsigned int = 0) const override
    {
      return point.square();
    }
  };

  void
  print_rows(const dealii::AffineConstraints<double> &constraints,
             const dealii::types::global_dof_index size)
  {
    using namespace dealii;
    Vector<double> field(size);
    for (types::global_dof_index i = 0; i < field.size(); ++i)
      field[i] = i + 0.25;
    constraints.distribute(field);
    for (types::global_dof_index i = 0; i < field.size(); ++i)
      {
        const auto *entries = constraints.get_constraint_entries(i);
        std::cout << (entries != nullptr) << ' ' << constraints.get_inhomogeneity(i)
                  << ' ' << field[i];
        if (entries != nullptr)
          for (const auto &[master, weight] : *entries)
            std::cout << ' ' << master << ' ' << weight;
        std::cout << '\n';
      }
  }

  void
  print_constraint_rows(const unsigned int degree, const std::string_view boundary)
  {
    using namespace dealii;
    Triangulation<2> tria;
    // The seven-cell nonconforming square from the step-6 reference.
    GridGenerator::subdivided_hyper_cube(tria, 2, 0., 1., boundary == "bottom");
    tria.begin_active()->set_refine_flag();
    tria.execute_coarsening_and_refinement();
    const FE_Q<2> element(degree);
    DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);

    AffineConstraints<double> constraints;
    DoFTools::make_hanging_node_constraints(dofs, constraints);
    if (boundary != "none")
      VectorTools::interpolate_boundary_values(
        get_default_linear_mapping(tria), dofs, boundary == "bottom" ? 2 : 0,
        Functions::ConstantFunction<2>(boundary == "bottom" ? 3.5 : 0.0), constraints);
    constraints.close();

    print_rows(constraints, dofs.n_dofs());
  }

  void
  print_custom_constraint_rows(const double offset)
  {
    using namespace dealii;
    Triangulation<2> tria;
    GridGenerator::subdivided_hyper_cube(tria, 2, 0., 1.);
    const FE_Q<2> element(1);
    DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);

    AffineConstraints<double> constraints;
    constraints.add_line(0);
    constraints.add_entry(0, 1, -1.);
    constraints.add_entry(0, 2, -1.);
    constraints.set_inhomogeneity(0, offset);
    constraints.add_line(1);
    constraints.add_entry(1, 3, 0.5);
    constraints.add_entry(1, 8, 0.5);
    constraints.set_inhomogeneity(1, 0.5 * offset);
    constraints.close();

    print_rows(constraints, dofs.n_dofs());
  }

  void
  evaluate_boundary(const unsigned int degree, const bool adaptive)
  {
    using namespace dealii;
    Triangulation<2> tria;
    GridGenerator::subdivided_hyper_rectangle(tria, {2, 2}, Point<2>(), Point<2>(1, 1), true);
    if (adaptive)
      {
        tria.begin_active()->set_refine_flag();
        tria.execute_coarsening_and_refinement();
      }

    const FE_Q<2> element(degree);
    DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(element);
    const auto &mapping = get_default_linear_mapping(tria);
    AffineConstraints<double> constraints;
    DoFTools::make_hanging_node_constraints(dofs, constraints);
    VectorTools::interpolate_boundary_values(mapping, dofs, 1, RadiusSquared{}, constraints);
    constraints.close();

    const auto size = dofs.n_dofs();
    Vector<double> initial(size), lifting(size);
    for (types::global_dof_index i = 0; i < size; ++i)
      initial[i] = i + 0.25;
    constraints.distribute(initial);
    constraints.distribute(lifting);

    // Build the unconstrained stiffness directly, then form -C^T K g.
    FullMatrix<double> stiffness(size, size);
    FEValues<2> values(mapping, element, QGauss<2>(3), update_gradients | update_JxW_values);
    std::vector<types::global_dof_index> indices(element.n_dofs_per_cell());
    for (const auto &cell : dofs.active_cell_iterators())
      {
        cell->get_dof_indices(indices);
        values.reinit(cell);
        for (const auto q : values.quadrature_point_indices())
          for (const auto i : values.dof_indices())
            for (const auto j : values.dof_indices())
              stiffness(indices[i], indices[j]) +=
                values.shape_grad(i, q) * values.shape_grad(j, q) * values.JxW(q);
      }

    Vector<double> applied(size), direction(size);
    stiffness.vmult(applied, lifting);
    for (types::global_dof_index i = 0; i < size; ++i)
      {
        const bool constrained = constraints.is_constrained(i);
        double rhs = 0;
        if (!constrained)
          {
            direction = 0;
            direction[i] = 1;
            constraints.distribute(direction);
            direction -= lifting;
            rhs = -(direction * applied);
          }
        std::cout << constrained << ' ' << constraints.get_inhomogeneity(i) << ' '
                  << initial[i] << ' ' << rhs << '\n';
      }
  }

  // Independent of the Python bindings and assembly bridge.
  template <typename Element>
  void
  evaluate_rectangle(const char *name, const bool simplices)
  {
    dealii::Triangulation<2> tria;
    const dealii::Point<2> lo(1, 2), hi(3, 5);
    if (simplices)
      dealii::GridGenerator::subdivided_hyper_rectangle_with_simplices(
        tria, {2, 3}, lo, hi, true);
    else
      dealii::GridGenerator::subdivided_hyper_rectangle(tria, {2, 3}, lo, hi, true);

    Element linear(1), quadratic(2);
    dealii::DoFHandler<2> dofs(tria);
    dofs.distribute_dofs(linear);
    const auto linear_size = dofs.n_dofs();
    dofs.distribute_dofs(quadratic);
    const auto &mapping = dealii::get_default_linear_mapping(tria);
    const dealii::Quadrature<2> rule = simplices ?
      dealii::Quadrature<2>(dealii::QGaussSimplex<2>(3)) :
      dealii::Quadrature<2>(dealii::QGauss<2>(3));
    dealii::FEValues<2> values(mapping, quadratic, rule,
      dealii::update_quadrature_points | dealii::update_JxW_values);
    double area = 0, x_moment = 0, y_moment = 0, mixed_moment = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      {
        values.reinit(cell);
        for (const auto q : values.quadrature_point_indices())
          {
            const auto &point = values.quadrature_point(q);
            const double weight = values.JxW(q);
            area += weight;
            x_moment += point[0] * weight;
            y_moment += point[1] * weight;
            mixed_moment += point[0] * point[0] * point[1] * weight;
          }
      }

    std::cout << name << ' ' << tria.n_active_cells() << ' ' << linear_size
              << ' ' << dofs.n_dofs() << ' ' << std::setprecision(17)
              << area << ' ' << x_moment << ' ' << y_moment << ' ' << mixed_moment;
    for (const auto id : tria.get_boundary_ids())
      std::cout << ' ' << static_cast<unsigned int>(id);
    std::cout << '\n';
  }
}

int
main(int argc, char **argv)
{
  if (argc == 3 && std::string_view(argv[1]) == "--custom-constraint-rows")
    {
      std::cout << std::setprecision(17);
      print_custom_constraint_rows(std::string_view(argv[2]) == "offset" ? 2. : 0.);
      return 0;
    }
  if (argc == 4 && std::string_view(argv[1]) == "--constraint-rows")
    {
      std::cout << std::setprecision(17);
      print_constraint_rows(std::string_view(argv[2]) == "2" ? 2 : 1, argv[3]);
      return 0;
    }
  if (argc == 2 && std::string_view(argv[1]) == "--mixed-fesystem")
    {
      print_mixed_fesystem();
      return 0;
    }
  if (argc == 2 && std::string_view(argv[1]) == "--cuthill-mckee")
    {
      print_cuthill_mckee_cells();
      return 0;
    }
  if (argc == 3)
    {
      std::cout << std::setprecision(17);
      evaluate_boundary(std::string_view(argv[1]) == "2" ? 2 : 1,
                        std::string_view(argv[2]) == "adaptive");
      return 0;
    }
  evaluate_rectangle<dealii::FE_Q<2>>("quadrilateral", false);
  evaluate_rectangle<dealii::FE_SimplexP<2>>("triangle", true);
}
