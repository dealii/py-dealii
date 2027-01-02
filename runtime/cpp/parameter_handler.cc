#include <deal.II/base/parameter_handler.h>
#include <deal.II/base/patterns.h>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <sstream>
#include <stdexcept>

namespace nb = nanobind;

namespace py_dealii
{
  void
  register_parameter_handler(nb::module_ &module)
  {
    using dealii::ParameterHandler;
    namespace Patterns = dealii::Patterns;
    using namespace nb::literals;

    nb::class_<Patterns::PatternBase>(module, "_ParameterPattern")
      .def("matches", &Patterns::PatternBase::match, "value"_a);
    nb::class_<Patterns::Integer, Patterns::PatternBase>(module, "_IntegerPattern")
      .def(nb::init<int, int>(), "lower"_a, "upper"_a);
    nb::class_<Patterns::Double, Patterns::PatternBase>(module, "_DoublePattern")
      .def(nb::init<double, double>(), "lower"_a, "upper"_a);
    nb::class_<Patterns::Bool, Patterns::PatternBase>(module, "_BoolPattern")
      .def(nb::init<>());
    nb::class_<Patterns::Selection, Patterns::PatternBase>(module, "_SelectionPattern")
      .def(nb::init<const std::string &>(), "choices"_a);
    nb::class_<Patterns::Anything, Patterns::PatternBase>(module, "_AnythingPattern")
      .def(nb::init<>());

    nb::class_<ParameterHandler>(module, "_ParameterHandler")
      .def(nb::init<>())
      .def("enter", [](ParameterHandler &parameters, const std::string &name) {
        parameters.enter_subsection(name);
      }, "name"_a)
      .def("leave", &ParameterHandler::leave_subsection)
      .def("declare", [](ParameterHandler &parameters, const std::string &name,
                         const std::string &value, const Patterns::PatternBase &pattern,
                         const std::string &description) {
        parameters.declare_entry(name, value, pattern, description);
      }, "name"_a, "value"_a, "pattern"_a, "description"_a)
      .def("get", [](const ParameterHandler &parameters, const std::string &name) {
        return parameters.get(name);
      }, "name"_a)
      .def("set", [](ParameterHandler &parameters, const std::string &name,
                     const std::string &value) { parameters.set(name, value); },
           "name"_a, "value"_a)
      .def("parse", [](ParameterHandler &parameters, const std::string &text,
                       const std::string &source) {
        std::istringstream input(text);
        try
          {
            parameters.parse_input(input, source);
          }
        catch (const dealii::ExceptionBase &error)
          {
            throw std::invalid_argument(error.what());
          }
      }, "text"_a, "source"_a)
      .def("format", [](const ParameterHandler &parameters) {
        std::ostringstream result;
        parameters.print_parameters(result, ParameterHandler::PRM);
        return result.str();
      });
  }
}
