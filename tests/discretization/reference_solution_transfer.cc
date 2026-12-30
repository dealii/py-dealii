#include <deal.II/base/function_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/grid/grid_generator.h>
#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/solution_transfer.h>
#include <deal.II/numerics/vector_tools.h>

#include <iomanip>
#include <iostream>
#include <string_view>

namespace
{
  class Polynomial : public dealii::Function<2>
  {
  public:
    explicit Polynomial(const unsigned int degree)
      : degree(degree)
    {}

    double
    value(const dealii::Point<2> &point, const unsigned int) const override
    {
      const auto x = point[0], y = point[1];
      return 1. + 2. * x - 3. * y + (degree == 2 ? x * x + x * y + 2. * y * y : 0.);
    }

  private:
    const unsigned int degree;
  };

  void
  run(const unsigned int degree, const std::string_view change)
  {
    dealii::Triangulation<2> mesh;
    dealii::GridGenerator::subdivided_hyper_rectangle(
      mesh, {2, 1}, dealii::Point<2>(0., 0.), dealii::Point<2>(1., 1.), true);
    if (change != "refine")
      mesh.refine_global(1);

    const dealii::FE_Q<2> element(degree);
    dealii::DoFHandler<2> handler(mesh);
    handler.distribute_dofs(element);
    dealii::Vector<double> input(handler.n_dofs());
    dealii::VectorTools::interpolate(handler, Polynomial(degree), input);

    for (const auto &cell : mesh.active_cell_iterators())
      {
        const auto center = cell->center();
        if (change == "coarsen" || (change == "mixed" && center[0] < .5))
          cell->set_coarsen_flag();
        else if (change == "refine" || (center[0] > .75 && center[1] < .5))
          cell->set_refine_flag();
      }

    // The oracle uses the unified API and completes every attachment.
    dealii::SolutionTransfer<2> transfer(handler);
    mesh.prepare_coarsening_and_refinement();
    transfer.prepare_for_coarsening_and_refinement(input);
    mesh.execute_coarsening_and_refinement();
    handler.distribute_dofs(element);
    dealii::Vector<double> output(handler.n_dofs());
    transfer.interpolate(output);

    dealii::AffineConstraints<double> constraints;
    dealii::DoFTools::make_hanging_node_constraints(handler, constraints);
    if (change == "mixed")
      dealii::VectorTools::interpolate_boundary_values(
        handler, 2, dealii::Functions::ConstantFunction<2>(7.), constraints);
    constraints.close();
    constraints.distribute(output);

    std::cout << degree << ' ' << change << ' ' << mesh.n_active_cells();
    for (const auto value : output)
      std::cout << ' ' << value;
    std::cout << '\n';
  }
}

int
main()
{
  std::cout << std::setprecision(17);
  for (const auto degree : {1U, 2U})
    for (const auto change : {"refine", "coarsen", "mixed"})
      run(degree, change);
}
