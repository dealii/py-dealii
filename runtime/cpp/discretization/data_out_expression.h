#ifndef PY_DEALII_DATA_OUT_EXPRESSION_H
#define PY_DEALII_DATA_OUT_EXPRESSION_H

#include "assembly/evaluation_error.h"

#include <deal.II/base/quadrature_lib.h>
#include <deal.II/dofs/dof_handler.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/lac/vector.h>
#include <deal.II/numerics/data_postprocessor.h>

#include <nanobind/ndarray.h>
#include <dlfcn.h>

#include <algorithm>
#include <exception>
#include <iomanip>
#include <limits>
#include <locale>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace py_dealii::data_out
{
  using Values = nanobind::ndarray<nanobind::numpy, const double, nanobind::ndim<1>,
                                   nanobind::c_contig, nanobind::device::cpu>;
  using InputDescriptor = std::tuple<std::string, unsigned int, unsigned int, unsigned int>;
  using ExpressionData = std::tuple<std::string, std::vector<unsigned int>, std::vector<Values>,
                                    std::vector<InputDescriptor>, std::vector<double>>;

  template <int dim, int spacedim>
  class ExpressionPostprocessor : public dealii::DataPostprocessor<spacedim>
  {
  public:
    using Handler = dealii::DoFHandler<dim, spacedim>;
    using Mapping = dealii::Mapping<dim, spacedim>;
    using ScalarInputs = dealii::DataPostprocessorInputs::Scalar<spacedim>;
    using VectorInputs = dealii::DataPostprocessorInputs::Vector<spacedim>;

    ExpressionPostprocessor(const std::string &name,
                            const ExpressionData &data,
                            const Handler &handler,
                            const Mapping &mapping,
                            const unsigned int subdivisions,
                            const bool mask_invalid)
      : name(name)
      , mask_invalid(mask_invalid)
      , mapping(mapping)
      , constants(std::get<4>(data))
      , library(dlopen(std::get<0>(data).c_str(), RTLD_NOW | RTLD_LOCAL))
    {
      if (!library)
        throw std::runtime_error("DataOut field " + name + ": could not load kernel: " + dlerror());
      namespace interpretation = dealii::DataComponentInterpretation;
      const auto &shape = std::get<1>(data);
      if (shape.empty())
        {
          components = 1;
          kind = interpretation::component_is_scalar;
        }
      else if (shape == std::vector<unsigned int>{spacedim})
        {
          components = spacedim;
          kind = spacedim == 1 ? interpretation::component_is_scalar :
                                 interpretation::component_is_part_of_vector;
        }
      else if (shape == std::vector<unsigned int>{spacedim, spacedim})
        {
          components = spacedim * spacedim;
          kind = interpretation::component_is_part_of_tensor;
        }
      else
        throw std::invalid_argument("DataOut field " + name + ": unsupported expression output shape");
      const auto input_components = handler.get_fe().n_components();
      if (input_components != 1 && input_components != spacedim)
        throw std::invalid_argument("DataOut expressions require a scalar or spatial vector DoF layout");

      const auto &coefficients = std::get<2>(data);
      const auto &descriptors = std::get<3>(data);
      const auto input_count = symbol<Count>("dealii_ufl_input_count_v1")();
      const auto output_count = symbol<Count>("dealii_ufl_output_count_v1")();
      if (input_count != descriptors.size() || input_count != constants.size() ||
          output_count != components)
        throw std::invalid_argument("DataOut field " + name + ": kernel buffer sizes do not match");
      batch = symbol<Batch>("dealii_ufl_batch_v1");
      if (!mask_invalid)
        {
          diagnose = symbol<Diagnose>("dealii_ufl_diagnose_v1");
          flags |= dealii::update_quadrature_points;
        }

      // The first vector is sampled by DataOut. A coefficient-free expression
      // still needs an attached vector to register a native postprocessor.
      fields.resize(std::max(std::size_t(1), coefficients.size()));
      field_flags.resize(fields.size(), dealii::update_default);
      for (std::size_t i = 0; i < fields.size(); ++i)
        {
          fields[i].reinit(handler.n_dofs());
          if (i < coefficients.size())
            {
              const auto &values = coefficients[i];
              if (values.shape(0) != handler.n_dofs())
                throw std::invalid_argument("DataOut expression values do not match the DoF layout");
              std::copy_n(values.data(), values.shape(0), fields[i].begin());
            }
        }

      for (const auto &[source, field, component, axis] : descriptors)
        {
          if (source == "constant")
            inputs.push_back({Source::constant, 0, 0, 0});
          else if (source == "coordinate" && axis < spacedim)
            {
              inputs.push_back({Source::coordinate, 0, 0, axis});
              flags |= dealii::update_quadrature_points;
            }
          else if (field < coefficients.size() && component < input_components && source == "value")
            {
              inputs.push_back({Source::value, field, component, 0});
              field_flags[field] |= dealii::update_values;
            }
          else if (field < coefficients.size() && component < input_components &&
                   source == "gradient" && axis < spacedim)
            {
              inputs.push_back({Source::gradient, field, component, axis});
              field_flags[field] |= dealii::update_gradients;
            }
          else
            throw std::invalid_argument("DataOut field " + name + ": invalid kernel input");
        }
      flags |= field_flags.front();
      for (std::size_t i = 1; i < field_flags.size(); ++i)
        secondary_flags |= field_flags[i];
      if (secondary_flags != dealii::update_default)
        {
          // Use the reference points and ordering of native DataOut. Its
          // triangle sequence is vertices followed by edge midpoints for P2.
          if constexpr (dim == 2)
            if (handler.get_fe().reference_cell().is_simplex())
              {
                std::vector<dealii::Point<dim>> points{{0., 0.}, {1., 0.}, {0., 1.}};
                if (subdivisions == 2)
                  points.insert(points.end(), {{.5, 0.}, {.5, .5}, {0., .5}});
                secondary_rule = dealii::Quadrature<dim>(points);
                return;
              }
          secondary_rule = dealii::QIterated<dim>(dealii::QTrapezoid<1>(), subdivisions);
        }
    }

    const dealii::Vector<double> &
    primary_vector() const
    {
      return fields.front();
    }

    std::vector<std::string>
    get_names() const override
    {
      std::vector<std::string> names(components, name);
      if (mask_invalid)
        names.push_back(name + "_valid");
      return names;
    }

    std::vector<dealii::DataComponentInterpretation::DataComponentInterpretation>
    get_data_component_interpretation() const override
    {
      std::vector interpretations(components, kind);
      if (mask_invalid)
        interpretations.push_back(dealii::DataComponentInterpretation::component_is_scalar);
      return interpretations;
    }

    dealii::UpdateFlags
    get_needed_update_flags() const override
    {
      return flags;
    }

    void
    evaluate_scalar_field(const ScalarInputs &input,
                          std::vector<dealii::Vector<double>> &output) const override
    {
      evaluate_safely(input, output);
    }

    void
    evaluate_vector_field(const VectorInputs &input,
                          std::vector<dealii::Vector<double>> &output) const override
    {
      evaluate_safely(input, output);
    }

    void
    rethrow_failure() const
    {
      if (failure)
        std::rethrow_exception(failure);
    }

    void
    raise_invalid_sample() const
    {
      if (invalid_sample)
        throw assembly::PointwiseEvaluationError(invalid_sample->message);
    }

  private:
    template <typename FieldInputs>
    void
    evaluate_safely(const FieldInputs &input, std::vector<dealii::Vector<double>> &output) const
    {
      // deal.II's WorkStream can terminate on an exception from its worker.
      // Defer propagation until build_patches() has joined all workers.
      try
        {
          evaluate(input, output);
        }
      catch (...)
        {
          std::lock_guard lock(failure_mutex);
          if (!failure)
            failure = std::current_exception();
        }
    }

    enum class Source { constant, coordinate, value, gradient };

    struct Input
    {
      Source source;
      unsigned int field;
      unsigned int component;
      unsigned int axis;
    };

    struct LibraryClose
    {
      void operator()(void *handle) const { dlclose(handle); }
    };

    using Count = unsigned int (*)();
    using Batch = int (*)(int, const unsigned char *, const double *, double *);
    using Diagnose = const char *(*)(const double *, double *, double *);

    struct InvalidSample
    {
      unsigned int cell_index;
      std::string message;
    };

    template <typename Cell>
    void
    record_invalid_sample(const Cell &cell,
                          const std::size_t sample,
                          const dealii::Point<spacedim> &point,
                          const double *input,
                          double *output) const
    {
      double value;
      const char *operation = diagnose(input, output, &value);
      if (operation == nullptr)
        throw std::logic_error("DataOut checked kernel and diagnostic replay disagree");
      std::lock_guard lock(failure_mutex);
      const auto cell_index = cell->active_cell_index();
      // Each cell is visited once and the batch reports its first failing point.
      if (invalid_sample && invalid_sample->cell_index <= cell_index)
        return;
      std::ostringstream message;
      message.imbue(std::locale::classic());
      message << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "DataOut field '" << name << "', cell " << cell->id().to_string()
              << ", patch point " << sample << " at (" << point << "): "
              << operation << ", offending value " << value;
      invalid_sample = InvalidSample{cell_index, message.str()};
    }

    template <typename Signature>
    Signature
    symbol(const char *entry) const
    {
      dlerror();
      auto *address = dlsym(library.get(), entry);
      if (const char *error = dlerror())
        throw std::runtime_error("DataOut field " + name + ": incompatible kernel ABI: " + error);
      return reinterpret_cast<Signature>(address);
    }

    template <typename FieldInputs>
    void
    evaluate(const FieldInputs &input, std::vector<dealii::Vector<double>> &output) const
    {
      const auto &cell = input.template get_cell<dim>();
      const auto n_points = output.size();
      std::vector<FieldInputs> secondary(fields.size());
      if (secondary_flags != dealii::update_default)
        {
          if (secondary_rule.size() != n_points)
            throw std::runtime_error("DataOut patch points do not match the secondary field rule");
          dealii::FEValues<dim, spacedim> evaluator(
            mapping, cell->get_fe(), secondary_rule, secondary_flags);
          evaluator.reinit(cell);
          for (std::size_t i = 1; i < fields.size(); ++i)
            {
              if (field_flags[i] & dealii::update_values)
                {
                  auto &values = secondary[i].solution_values;
                  values.resize(n_points);
                  if constexpr (std::is_same_v<FieldInputs, VectorInputs>)
                    for (auto &point : values)
                      point.reinit(cell->get_fe().n_components());
                  evaluator.get_function_values(fields[i], values);
                }
              if (field_flags[i] & dealii::update_gradients)
                {
                  auto &gradients = secondary[i].solution_gradients;
                  gradients.resize(n_points);
                  if constexpr (std::is_same_v<FieldInputs, VectorInputs>)
                    for (auto &point : gradients)
                      point.resize(cell->get_fe().n_components());
                  evaluator.get_function_gradients(fields[i], gradients);
                }
            }
        }

      // ABI v1 uses sample-major buffers and reports the first failing lane.
      // Supply an address even when a literal kernel has zero input columns.
      std::vector<double> packed(std::max(std::size_t(1), n_points * inputs.size()));
      for (std::size_t q = 0; q < n_points; ++q)
        for (std::size_t i = 0; i < inputs.size(); ++i)
          {
            const auto &[source, field, component, axis] = inputs[i];
            const auto &samples = field == 0 ? input : secondary[field];
            double &sample = packed[q * inputs.size() + i];
            switch (source)
              {
                case Source::constant:
                  sample = constants[i];
                  break;
                case Source::coordinate:
                  sample = input.evaluation_points[q][axis];
                  break;
                case Source::value:
                  if constexpr (std::is_same_v<FieldInputs, ScalarInputs>)
                    sample = samples.solution_values[q];
                  else
                    sample = samples.solution_values[q][component];
                  break;
                case Source::gradient:
                  if constexpr (std::is_same_v<FieldInputs, ScalarInputs>)
                    sample = samples.solution_gradients[q][axis];
                  else
                    sample = samples.solution_gradients[q][component][axis];
                  break;
              }
          }
      const std::vector<unsigned char> active(n_points, 1);
      std::vector<double> result(n_points * components);
      if (mask_invalid)
        for (auto &point : output)
          point[components] = 1.;
      for (std::size_t start = 0; start < n_points;)
        {
          const int status = batch(n_points - start, active.data() + start,
                                   packed.data() + start * inputs.size(),
                                   result.data() + start * components);
          if (status == 0)
            break;
          if (status < 0 || static_cast<std::size_t>(status) > n_points - start)
            throw std::logic_error("DataOut checked kernel returned an invalid batch status");
          const std::size_t sample = start + status - 1;
          auto *row = result.data() + sample * components;
          if (!mask_invalid)
            {
              record_invalid_sample(cell, sample, input.evaluation_points[sample],
                                    packed.data() + sample * inputs.size(), row);
              return;
            }
          std::fill_n(row, components, std::numeric_limits<double>::quiet_NaN());
          output[sample][components] = 0.;
          // Earlier rows succeeded. Resume at the next point after the failure.
          start = sample + 1;
        }
      for (std::size_t q = 0; q < n_points; ++q)
        for (unsigned int component = 0; component < components; ++component)
          output[q][component] = result[q * components + component];
    }

    const std::string name;
    const bool mask_invalid;
    unsigned int components;
    dealii::DataComponentInterpretation::DataComponentInterpretation kind;
    const Mapping &mapping;
    const std::vector<double> constants;
    const std::unique_ptr<void, LibraryClose> library;
    Batch batch;
    Diagnose diagnose = nullptr;
    std::vector<Input> inputs;
    std::vector<dealii::Vector<double>> fields;
    std::vector<dealii::UpdateFlags> field_flags;
    dealii::UpdateFlags flags = dealii::update_default;
    dealii::UpdateFlags secondary_flags = dealii::update_default;
    dealii::Quadrature<dim> secondary_rule;
    mutable std::mutex failure_mutex;
    mutable std::exception_ptr failure;
    mutable std::optional<InvalidSample> invalid_sample;
  };
}

#endif
