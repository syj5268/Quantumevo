/* CirKit: A circuit toolkit
 * Copyright (C) 2009-2015  University of Bremen
 * Copyright (C) 2015-2017  EPFL
 *
 * Permission is hereby granted, free of charge, to any person
 * obtaining a copy of this software and associated documentation
 * files (the "Software"), to deal in the Software without
 * restriction, including without limitation the rights to use,
 * copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following
 * conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
 * OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT
 * HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
 * WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 */

/**
 * @file hdbs.hpp
 *
 * @brief Hierarhical DD-based synthesis.
 *
 * @author Mathias Soeken
 * @since  2.3
 */

#ifndef CLI_HDBS_COMMAND_HPP
#define CLI_HDBS_COMMAND_HPP

#include <cli/cirkit_command.hpp>

namespace cirkit
{

class hdbs_command : public cirkit_command
{
public:
  hdbs_command( const environment::ptr& env );

protected:
  rules validity_rules() const;
  void execute();

public:
  nlohmann::json log() const;

private:
  bool        complemented_edges  = true;
  unsigned    reordering          = 4u;
  std::string kfdd_filename;
  unsigned    kfdd_decomposition  = 0u;
  unsigned    kfdd_reordering     = 0u;
  std::string pla_filename;
  std::string ordering_str;  // comma-separated ordering
  bool        reorder_after_ordering = false;
  unsigned    reorder_seed = 0u;
  bool        no_synthesis          = false;  // skip circuit synthesis
  bool        output_structure      = false;  // output BDD structure info
  double      genetic_budget_scale  = 1.0;    // scale both CUDD genetic population/xovers
  double      genetic_population_scale = 0.0; // scale only CUDD genetic population (0 = use budget/default)
  double      genetic_xovers_scale  = 0.0;    // scale only CUDD genetic crossovers (0 = use budget/default)
  bool        double_genetic_budget = false;  // legacy alias for scale 2.0
};

}

#endif

// Local Variables:
// c-basic-offset: 2
// eval: (c-set-offset 'substatement-open 0)
// eval: (c-set-offset 'innamespace 0)
// End:
