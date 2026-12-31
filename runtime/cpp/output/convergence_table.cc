#include "output/convergence_table.h"

#include <deal.II/base/convergence_table.h>

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace nb = nanobind;

namespace py_dealii
{
  namespace
  {
    using NativeConvergence = dealii::ConvergenceTable;
    using Cell = std::variant<int, std::uint64_t, double, std::string>;
    enum class CellType { integer, unsigned_integer, real, text };

    Cell as_cell(nb::handle value)
    {
      if (PyLong_Check(value.ptr()) && !PyBool_Check(value.ptr()))
        {
          int overflow = 0;
          const auto signed_number = PyLong_AsLongLongAndOverflow(value.ptr(), &overflow);
          if (PyErr_Occurred())
            throw nb::python_error();
          if (overflow < 0 || (overflow == 0 && signed_number < 0))
            {
              if (overflow < 0 || signed_number < std::numeric_limits<int>::min())
                throw std::overflow_error("negative table value is outside the native int range");
              return static_cast<int>(signed_number);
            }
          const auto number = PyLong_AsUnsignedLongLong(value.ptr());
          if (PyErr_Occurred())
            throw nb::python_error();
          return static_cast<std::uint64_t>(number);
        }
      if (PyFloat_Check(value.ptr()))
        {
          const auto number = PyFloat_AsDouble(value.ptr());
          if (!std::isfinite(number))
            throw nb::value_error("table values must be finite");
          return number;
        }
      if (PyUnicode_Check(value.ptr()))
        return nb::cast<std::string>(value);
      throw nb::type_error("table values must be integers, real numbers or strings");
    }

    bool is_rate_key(const std::string &key)
    {
      const auto ends_with = [&key](const std::string &suffix) {
        return key.size() >= suffix.size() &&
               key.compare(key.size() - suffix.size(), suffix.size(), suffix) == 0;
      };
      return ends_with("...red.rate") || ends_with("...red.rate.log2");
    }

    template <typename Native>
    class CheckedTable : public Native
    {
    public:
      virtual ~CheckedTable() = default;

      void append_value(const std::string &key, nb::handle value)
      {
        const auto cell = as_cell(value);
        check_cell(key, cell);
        const auto source = source_types.find(key);
        if (source == source_types.end() && schema_fixed)
          throw nb::value_error("table columns are already fixed");
        const auto size = source == source_types.end() ? 0 : source->second.size();
        if (size > completed_rows)
          throw nb::value_error("finish the current row before adding another value to this column");
        append_cell(key, cell);
        schema_fixed |= size != 0;
        if (row_complete())
          ++completed_rows;
      }

      void append_row(const nb::kwargs &row)
      {
        require_complete_row();
        if (row.size() == 0)
          throw nb::value_error("add_row requires at least one column");
        if (!source_types.empty() && row.size() != source_types.size())
          throw nb::value_error("add_row requires every source column");

        std::vector<std::pair<std::string, Cell>> validated;
        validated.reserve(row.size());
        for (const auto &[name, value] : row)
          {
            auto key = nb::cast<std::string>(name);
            auto cell = as_cell(value);
            check_cell(key, cell);
            if (!source_types.empty() && source_types.count(key) == 0)
              throw nb::value_error("add_row requires the existing source columns");
            validated.emplace_back(std::move(key), std::move(cell));
          }
        for (const auto &[key, cell] : validated)
          append_cell(key, cell);
        ++completed_rows;
        schema_fixed = true;
      }

      void order(const std::vector<std::string> &keys)
      {
        std::set<std::string> selected;
        const auto select = [&selected](const std::string &key) {
          if (!selected.insert(key).second)
            throw nb::value_error("column order selects a column more than once");
        };
        for (const auto &key : keys)
          {
            const auto group = supercolumns.find(key);
            if (group == supercolumns.end())
              {
                require_column(key);
                select(key);
              }
            else
              for (const auto &member : group->second)
                select(member);
          }
        set_column_order(keys);
      }

      void group(const std::string &key, const std::string &superkey)
      {
        require_column(key);
        if (superkey.empty() || reserved_key(superkey) ||
            (key != superkey && columns.count(superkey) != 0 && supercolumns.count(superkey) == 0))
          throw nb::value_error("invalid supercolumn name");
        const auto existing = group_of(key);
        if (existing != supercolumns.end())
          {
            if (existing->first != superkey)
              throw nb::value_error("a column can belong to only one supercolumn");
            return;
          }
        add_column_to_supercolumn(key, superkey);
      }

      void precision(const std::string &key, unsigned int digits)
      {
        require_column(key);
        set_precision(key, digits);
      }

      void scientific(const std::string &key, bool enabled)
      {
        require_column(key);
        if (enabled && has_text(key))
          throw nb::type_error("scientific formatting requires a numeric column");
        set_scientific(key, enabled);
      }

      void tex_caption(const std::string &key, const std::string &caption)
      {
        require_column(key);
        set_tex_caption(key, caption);
      }

      void tex_supercaption(const std::string &key, const std::string &caption)
      {
        if (supercolumns.count(key) == 0)
          throw nb::value_error("unknown supercolumn");
        set_tex_supercaption(key, caption);
      }

      void tex_format(const std::string &key, const std::string &format)
      {
        require_column(key);
        if (format != "l" && format != "c" && format != "r")
          throw nb::value_error("TeX column format must be l, c or r");
        set_tex_format(key, format);
      }

      std::string text()
      {
        prepare_output();
        std::ostringstream stream;
        write_text(stream);
        return stream.str();
      }

      std::string tex(bool with_header)
      {
        prepare_output();
        std::ostringstream stream;
        write_tex(stream, with_header);
        return stream.str();
      }

      nb::dict snapshot(bool formatted)
      {
        prepare_output();
        std::vector<std::string> selected;
        get_selected_columns(selected);
        nb::dict result;
        for (const auto &key : selected)
          {
            const auto &entries = columns.at(key).entries;
            const auto source = source_types.find(key);
            nb::list values;
            for (std::size_t row = 0; row < entries.size(); ++row)
              {
                const dealii::internal::TableEntry &entry = entries[row];
                if (formatted)
                  values.append(entry.get_cached_string());
                else
                  {
                    const auto type = source == source_types.end() ? CellType::real : source->second[row];
                    switch (type)
                      {
                        case CellType::integer: values.append(entry.get<int>()); break;
                        case CellType::unsigned_integer: values.append(entry.get<std::uint64_t>()); break;
                        case CellType::real: values.append(entry.get<double>()); break;
                        case CellType::text: values.append(entry.get<std::string>()); break;
                      }
                  }
              }
            result[nb::cast(key)] = values;
          }
        return result;
      }

    protected:
      using Native::columns;
      using Native::supercolumns;

      void require_column(const std::string &key) const
      {
        if (columns.count(key) == 0)
          throw nb::value_error(("unknown column: " + key).c_str());
      }

      auto group_of(const std::string &key) const
        -> typename decltype(supercolumns)::const_iterator
      {
        return std::find_if(supercolumns.begin(), supercolumns.end(), [&key](const auto &group) {
          return std::find(group.second.begin(), group.second.end(), key) != group.second.end();
        });
      }

      bool has_text(const std::string &key) const
      {
        const auto it = source_types.find(key);
        return it != source_types.end() &&
               std::find(it->second.begin(), it->second.end(), CellType::text) != it->second.end();
      }

      virtual bool reserved_key(const std::string &) const { return false; }
      virtual bool has_rates(const std::string &) const { return false; }
      virtual void refresh_rates() {}

      void require_complete_row() const
      {
        for (const auto &[key, types] : source_types)
          if (types.size() != completed_rows)
            throw nb::value_error("finish the current row before evaluating or displaying the table");
      }

      std::map<std::string, std::vector<CellType>> source_types;
      std::size_t completed_rows = 0;
      bool schema_fixed = false;

    private:
      void check_cell(const std::string &key, const Cell &cell) const
      {
        if (key.empty() || reserved_key(key) ||
            (source_types.count(key) == 0 && supercolumns.count(key) != 0))
          throw nb::value_error("invalid data column name");
        if (std::holds_alternative<std::string>(cell) && columns.count(key) != 0 &&
            (columns.at(key).scientific || has_rates(key)))
          throw nb::type_error("this column requires numeric values");
      }

      void append_cell(const std::string &key, const Cell &value)
      {
        std::visit([this, &key](const auto &entry) { this->add_value(key, entry); }, value);
        // TableEntry exposes typed getters, so retain the type, and keep the
        // actual value and its display cache in the native column.
        source_types[key].push_back(static_cast<CellType>(value.index()));
      }

      bool row_complete() const
      {
        return std::all_of(source_types.begin(), source_types.end(), [this](const auto &source) {
          return source.second.size() == completed_rows + 1;
        });
      }

      void prepare_output()
      {
        require_complete_row();
        refresh_rates();
      }

      // Protected deal.II storage and operations have a dependent base.
      using Native::add_column_to_supercolumn;
      using Native::add_value;
      using Native::get_selected_columns;
      using Native::set_column_order;
      using Native::set_precision;
      using Native::set_scientific;
      using Native::set_tex_caption;
      using Native::set_tex_format;
      using Native::set_tex_supercaption;
      using Native::write_tex;
      using Native::write_text;
    };

    using TableHandler = CheckedTable<dealii::TableHandler>;

    class ConvergenceTable : public CheckedTable<NativeConvergence>
    {
    public:
      void evaluate_rates(const std::string &key, const RateMode mode)
      {
        require_complete_row();
        const auto source = source_types.find(key);
        if (source == source_types.end())
          throw nb::value_error("rate source must be an existing data column");
        if (has_text(key))
          throw nb::type_error("rate source column must contain only numbers");
        if (mode != reduction_rate && mode != reduction_rate_log2)
          throw nb::value_error("invalid convergence rate mode");

        const auto group = group_of(key);
        if (group != supercolumns.end() && group->first != key)
          throw nb::value_error("rate source belongs to a different supercolumn");
        const auto rate_key = key + (mode == reduction_rate ? "...red.rate" : "...red.rate.log2");
        if (rates.count(rate_key) == 0)
          {
            refresh_rate(rate_key, key, mode);
            rates.emplace(rate_key, std::make_pair(key, mode));
          }
        else
          refresh_rate(rate_key, key, mode);
        schema_fixed = true;
      }

    private:
      bool reserved_key(const std::string &key) const override { return is_rate_key(key); }

      bool has_rates(const std::string &key) const override
      {
        return rates.count(key + "...red.rate") != 0 || rates.count(key + "...red.rate.log2") != 0;
      }

      void refresh_rates() override
      {
        for (const auto &[rate_key, request] : rates)
          refresh_rate(rate_key, request.first, request.second);
      }

      void refresh_rate(const std::string &rate_key, const std::string &key, RateMode mode)
      {
        const auto existing = columns.find(rate_key);
        const auto old_size = existing == columns.end() ? 0 : existing->second.entries.size();
        if (old_size == completed_rows)
          return;
        const auto digits = existing == columns.end() ? 2 : existing->second.precision;

        NativeConvergence::evaluate_convergence_rates(key, mode);
        auto &column = columns.at(rate_key);
        for (std::size_t row = old_size; row < column.entries.size(); ++row)
          if (row == 0 || !std::isfinite(column.entries[row].get<double>()))
            column.entries[row] =
              dealii::internal::TableEntry(std::numeric_limits<double>::quiet_NaN());
        column.precision = digits;
        column.invalidate_cache();
      }

      std::map<std::string, std::pair<std::string, RateMode>> rates;
    };

    template <typename Table>
    void bind_table(nb::class_<Table> &table)
    {
      table.def(nb::init<>())
        .def("_add_value", &Table::append_value)
        .def("_add_row", &Table::append_row)
        .def("_set_column_order", &Table::order)
        .def("_add_column_to_supercolumn", &Table::group)
        .def("_set_precision", &Table::precision)
        .def("_set_scientific", &Table::scientific)
        .def("_set_tex_caption", &Table::tex_caption)
        .def("_set_tex_supercaption", &Table::tex_supercaption)
        .def("_set_tex_format", &Table::tex_format)
        .def("_set_tex_table_caption", [](Table &self, const std::string &caption) {
          self.set_tex_table_caption(caption);
        })
        .def("_set_tex_table_label", [](Table &self, const std::string &label) {
          self.set_tex_table_label(label);
        })
        .def("_text", &Table::text)
        .def("_tex", &Table::tex)
        .def("_snapshot", &Table::snapshot);
    }
  }

  void register_convergence_table(nb::module_ &module)
  {
    auto generic = nb::class_<TableHandler>(module, "_TableHandler");
    bind_table(generic);
    auto convergence = nb::class_<ConvergenceTable>(module, "_ConvergenceTable");
    bind_table(convergence);
    convergence.def("_evaluate_rates", &ConvergenceTable::evaluate_rates);
    nb::enum_<NativeConvergence::RateMode>(convergence, "RateMode")
      .value("reduction_rate", NativeConvergence::reduction_rate)
      .value("reduction_rate_log2", NativeConvergence::reduction_rate_log2)
      .export_values();
  }
}
