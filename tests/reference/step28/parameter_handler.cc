#include <deal.II/base/parameter_handler.h>

#include <cmath>

int main(int argc, char **argv)
{
  if (argc != 2)
    return 2;
  dealii::ParameterHandler parameters;
  parameters.declare_entry("Finite element degree", "1", dealii::Patterns::Integer(1, 8));
  parameters.declare_entry("Number of energy groups", "1", dealii::Patterns::Integer(1, 8));
  parameters.declare_entry("Power iteration tolerance", "1e-8", dealii::Patterns::Double(0, 1));
  parameters.declare_entry("Refinement cycles", "1", dealii::Patterns::Integer(0, 12));
  parameters.parse_input(argv[1]);
  return !(parameters.get_integer("Finite element degree") == 2 &&
           parameters.get_integer("Number of energy groups") == 2 &&
           std::abs(parameters.get_double("Power iteration tolerance") - 1e-12) < 1e-25 &&
           parameters.get_integer("Refinement cycles") == 5);
}
