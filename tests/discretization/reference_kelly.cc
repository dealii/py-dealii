#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/component_mask.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/mapping_q1.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_refinement.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/error_estimator.h>
#include <deal.II/numerics/vector_tools_interpolate.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace
{
  class Field : public dealii::Function<2>
  {
  public:
    explicit Field(const bool jump)
      : jump(jump)
    {}

    double
    value(const dealii::Point<2> &point, const unsigned int) const override
    {
      const auto x = point[0], y = point[1];
      if (jump)
        return std::abs(x) * (1. + 0.5 * y + 0.25 * y * y) + 0.125 * std::abs(y) + 0.25 * x;
      return 2. + x - 2. * y;
    }

  private:
    const bool jump;
  };

  void
  run(const unsigned int degree, const bool adaptive, const bool jump, const unsigned int points)
  {
    dealii::Triangulation<2> mesh;
    dealii::GridGenerator::subdivided_hyper_rectangle(
      mesh, {2, 2}, dealii::Point<2>(-1., -1.), dealii::Point<2>(1., 1.), true);
    if (adaptive)
      {
        mesh.begin_active()->set_refine_flag();
        mesh.execute_coarsening_and_refinement();
      }

    const dealii::MappingQ1<2> mapping;
    const dealii::FE_Q<2> element(degree);
    dealii::DoFHandler<2> dofs(mesh);
    dofs.distribute_dofs(element);
    dealii::Vector<double> solution(dofs.n_dofs());
    dealii::VectorTools::interpolate(mapping, dofs, Field(jump), solution);
    dealii::AffineConstraints<double> constraints;
    dealii::DoFTools::make_hanging_node_constraints(dofs, constraints);
    constraints.close();
    constraints.distribute(solution);

    dealii::Vector<float> indicators(mesh.n_active_cells());
    dealii::KellyErrorEstimator<2>::estimate(mapping, dofs, dealii::QGauss<1>(points),
                                             {}, solution, indicators);
    if (jump)
      dealii::GridRefinement::refine_and_coarsen_fixed_number(mesh, indicators, 0.30, 0.25);

    std::cout << degree << ' ' << adaptive << ' ' << jump << ' ' << points << ' '
              << mesh.n_active_cells() << '\n';
    for (const auto value : solution)
      std::cout << value << ' ';
    std::cout << '\n';
    for (const auto &cell : mesh.active_cell_iterators())
      std::cout << cell->id().to_string() << ' ' << indicators[cell->active_cell_index()] << ' '
                << (cell->refine_flag_set() != dealii::RefinementCase<2>::no_refinement) << ' '
                << cell->coarsen_flag_set() << '\n';
  }

  class VectorField : public dealii::Function<2>
  {
  public:
    explicit VectorField(const bool zero_second)
      : dealii::Function<2>(2)
      , zero_second(zero_second)
    {}

    double
    value(const dealii::Point<2> &point, const unsigned int component) const override
    {
      const auto x = point[0], y = point[1];
      if (component == 0)
        return 2. * std::abs(x) * (1. + 0.25 * y);
      return zero_second ? 0. : 0.5 * std::abs(y) * (1. - 0.25 * x);
    }

  private:
    const bool zero_second;
  };

  void
  run_vector(const unsigned int degree, const bool adaptive,
             const bool zero_second, const unsigned int selector)
  {
    dealii::Triangulation<2> mesh;
    dealii::GridGenerator::subdivided_hyper_rectangle(
      mesh, {2, 2}, dealii::Point<2>(-1., -1.), dealii::Point<2>(1., 1.), true);
    if (adaptive)
      {
        mesh.begin_active()->set_refine_flag();
        mesh.execute_coarsening_and_refinement();
      }

    const dealii::MappingQ1<2> mapping;
    const dealii::FESystem<2> element(dealii::FE_Q<2>(degree), 2);
    dealii::DoFHandler<2> dofs(mesh);
    dofs.distribute_dofs(element);
    dealii::Vector<double> solution(dofs.n_dofs());
    dealii::VectorTools::interpolate(mapping, dofs, VectorField(zero_second), solution);
    dealii::AffineConstraints<double> constraints;
    dealii::DoFTools::make_hanging_node_constraints(dofs, constraints);
    constraints.close();
    constraints.distribute(solution);

    dealii::Vector<float> indicators(mesh.n_active_cells());
    const dealii::ComponentMask selection(std::vector<bool>{selector != 2, selector != 1});
    dealii::KellyErrorEstimator<2>::estimate(mapping, dofs, dealii::QGauss<1>(degree + 1),
                                             {}, solution, indicators, selection);
    dealii::GridRefinement::refine_and_coarsen_fixed_number(mesh, indicators, 0.30, 0.03);

    std::cout << degree << ' ' << adaptive << ' ' << zero_second << ' ' << selector << ' '
              << mesh.n_active_cells() << '\n';
    for (const auto value : solution)
      std::cout << value << ' ';
    std::cout << '\n';
    for (const auto &cell : mesh.active_cell_iterators())
      std::cout << cell->id().to_string() << ' ' << indicators[cell->active_cell_index()] << ' '
                << (cell->refine_flag_set() != dealii::RefinementCase<2>::no_refinement) << ' '
                << cell->coarsen_flag_set() << '\n';
  }
}

int
main()
{
  std::cout << std::setprecision(17);
  for (const auto degree : {1U, 2U})
    for (const bool adaptive : {false, true})
      {
        run(degree, adaptive, false, degree + 1);
        run(degree, adaptive, true, degree + 1);
      }
  run(2, true, true, 1);
  run(3, true, true, 4);
  for (const auto degree : {1U, 2U})
    for (const bool adaptive : {false, true})
      for (const bool zero_second : {false, true})
        for (const auto selector : {0U, 1U, 2U})
          run_vector(degree, adaptive, zero_second, selector);
}
