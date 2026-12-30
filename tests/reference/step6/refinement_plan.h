#pragma once

#include <deal.II/grid/tria.h>

#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace step6
{
  struct Marks
  {
    enum class Action : char
    {
      refine = 'r',
      coarsen = 'c'
    };

    unsigned int n_active_cells;
    std::map<std::string, Action> actions;
  };

  inline Marks
  collect_marks(const dealii::Triangulation<2> &mesh)
  {
    Marks marks{mesh.n_active_cells(), {}};
    for (const auto &cell : mesh.active_cell_iterators())
      if (cell->refine_flag_set())
        marks.actions.emplace(cell->id().to_string(), Marks::Action::refine);
      else if (cell->coarsen_flag_set())
        marks.actions.emplace(cell->id().to_string(), Marks::Action::coarsen);
    return marks;
  }

  inline void
  apply_marks(dealii::Triangulation<2> &mesh, const Marks &marks)
  {
    if (marks.n_active_cells != mesh.n_active_cells())
      throw std::runtime_error("refinement plan active cell count differs from the mesh");

    unsigned int applied = 0;
    for (const auto &cell : mesh.active_cell_iterators())
      if (const auto found = marks.actions.find(cell->id().to_string());
          found != marks.actions.end())
        {
          if (found->second == Marks::Action::refine)
            cell->set_refine_flag();
          else
            cell->set_coarsen_flag();
          ++applied;
        }

    if (applied != marks.actions.size())
      throw std::runtime_error("refinement plan references an inactive or unknown CellId");
  }

  inline std::vector<Marks>
  read_plan(const std::string &filename)
  {
    std::ifstream input(filename);
    std::string signature;
    unsigned int version, n_changes;
    if (!(input >> signature >> version >> n_changes) ||
        signature != "step6-refinement-plan" || version != 1 || n_changes > 7)
      throw std::runtime_error("invalid refinement plan header in " + filename);

    std::vector<Marks> plan;
    for (unsigned int cycle = 0; cycle != n_changes; ++cycle)
      {
        Marks marks;
        unsigned int index, n_actions;
        if (!(input >> signature >> index >> marks.n_active_cells >> n_actions) ||
            signature != "cycle" || index != cycle || n_actions > marks.n_active_cells)
          throw std::runtime_error("invalid refinement plan cycle header");
        for (unsigned int i = 0; i != n_actions; ++i)
          {
            char action;
            std::string id;
            if (!(input >> action >> id) || (action != 'r' && action != 'c') ||
                !marks.actions.emplace(id, static_cast<Marks::Action>(action)).second)
              throw std::runtime_error("invalid or duplicate refinement plan action");
          }
        plan.push_back(std::move(marks));
      }
    if (input >> signature)
      throw std::runtime_error("unexpected trailing entry in refinement plan");
    return plan;
  }

  inline void
  write_plan(const std::string &filename, const std::vector<Marks> &plan)
  {
    std::ofstream output(filename);
    output << "step6-refinement-plan 1 " << plan.size() << '\n';
    for (unsigned int cycle = 0; cycle != plan.size(); ++cycle)
      {
        output << "cycle " << cycle << ' ' << plan[cycle].n_active_cells << ' '
               << plan[cycle].actions.size() << '\n';
        for (const auto &[id, action] : plan[cycle].actions)
          output << static_cast<char>(action) << ' ' << id << '\n';
      }
    output.close();
    if (!output)
      throw std::runtime_error("could not write refinement plan to " + filename);
  }
}
