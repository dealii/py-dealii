#include <deal.II/base/parameter_handler.h>

#include <cmath>

int main(int argc, char **argv)
{
  if (argc != 2)
    return 2;

  // Declarations from deal.II v9.8.0, examples/step-32/step-32.cc.
  using namespace dealii;
  ParameterHandler prm;
  prm.declare_entry("End time", "1e8", Patterns::Double(0));
  prm.declare_entry("Initial global refinement", "2", Patterns::Integer(0));
  prm.declare_entry("Initial adaptive refinement", "2", Patterns::Integer(0));
  prm.declare_entry("Time steps between mesh refinement", "10", Patterns::Integer(1));
  prm.declare_entry("Generate graphical output", "false", Patterns::Bool());
  prm.declare_entry("Time steps between graphical output", "50", Patterns::Integer(1));

  prm.enter_subsection("Stabilization parameters");
  prm.declare_entry("alpha", "2", Patterns::Double(1, 2));
  prm.declare_entry("c_R", "0.11", Patterns::Double(0));
  prm.declare_entry("beta", "0.078", Patterns::Double(0));
  prm.leave_subsection();

  prm.enter_subsection("Discretization");
  prm.declare_entry("Stokes velocity polynomial degree", "2", Patterns::Integer(1));
  prm.declare_entry("Temperature polynomial degree", "2", Patterns::Integer(1));
  prm.declare_entry("Use locally conservative discretization", "true", Patterns::Bool());
  prm.leave_subsection();

  prm.parse_input(argv[1]);
  const bool run = prm.get_double("End time") == 1e8 &&
                   prm.get_integer("Initial global refinement") == 5 &&
                   prm.get_integer("Initial adaptive refinement") == 2 &&
                   prm.get_integer("Time steps between mesh refinement") == 10 &&
                   prm.get_bool("Generate graphical output") &&
                   prm.get_integer("Time steps between graphical output") == 50;

  prm.enter_subsection("Stabilization parameters");
  const bool stabilization = prm.get_double("alpha") == 2.0 &&
                             prm.get_double("c_R") == 0.5 &&
                             std::abs(prm.get_double("beta") - 0.078) < 1e-15;
  prm.leave_subsection();

  prm.enter_subsection("Discretization");
  const bool discretization = prm.get_integer("Stokes velocity polynomial degree") == 2 &&
                              prm.get_integer("Temperature polynomial degree") == 2 &&
                              prm.get_bool("Use locally conservative discretization");
  return !(run && stabilization && discretization);
}
