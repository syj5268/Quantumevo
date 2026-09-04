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

#include "hdbs.hpp"

#include <alice/rules.hpp>
#include <sstream>

#include <boost/algorithm/string.hpp>

#include <core/utils/bdd_utils.hpp>
#include <cli/stores.hpp>
#include <core/utils/timer.hpp>
#include <reversible/circuit.hpp>
#include <cli/reversible_stores.hpp>
#include <reversible/synthesis/dd_synthesis_p.hpp>
#include <tuple>
#include <limits>

namespace cirkit
{

hdbs_command::hdbs_command( const environment::ptr& env )
  : cirkit_command( env, "Hierarchical DD-based synthesis" )
{
  add_option( "--complemented_edges", complemented_edges, "use complemented edges in BDD", true );
  add_option( "--reordering", reordering, "0: CUDD_REORDER_SAME, 1: CUDD_REORDER_NONE, 2: CUDD_REORDER_RANDOM, 3: CUDD_REORDER_RANDOM_PIVOT, 4: CUDD_REORDER_SIFT, 5: CUDD_REORDER_SIFT_CONVERGE, 6: CUDD_REORDER_SYMM_SIFT, 7: CUDD_REORDER_SYMM_SIFT_CONV, 8: CUDD_REORDER_WINDOW2, 9: CUDD_REORDER_WINDOW3, 10: CUDD_REORDER_WINDOW4, 11: CUDD_REORDER_WINDOW2_CONV, 12: CUDD_REORDER_WINDOW3_CONV, 13: CUDD_REORDER_WINDOW4_CONV, 14: CUDD_REORDER_GROUP_SIFT, 15: CUDD_REORDER_GROUP_SIFT_CONV, 16: CUDD_REORDER_ANNEALING, 17: CUDD_REORDER_GENETIC, 18: CUDD_REORDER_LINEAR, 19: CUDD_REORDER_LINEAR_CONVERGE, 20: CUDD_REORDER_LAZY_SIFT, 21: CUDD_REORDER_EXACT, 22: CUDD_REORDER_FUNC", true );
  add_option( "--kfdd,-k", kfdd_filename, "synthesize from BLIF/PLA file using KFDD" );
  add_option( "--kfdd_decomposition", kfdd_decomposition, "KFDD decomposition type (0: Shannon, 1: positive Davio, 2: negative Davio)", true );
  add_option( "--kfdd_reordering", kfdd_reordering, "KFDD reordering (0: none, 1: exact_dtl_friedman, 2: exact_dtl_permutation, 3: dtl_sifting, 4: exact_friedman, 5: exact_permutation, 6: sifting, 7: sifting_and_dtl_sifting, 8: inverse)", true );
  add_option( "--pla,-p", pla_filename, "synthesize from PLA file using BDD" );
  add_option( "--ordering,-o", ordering_str, "custom variable ordering (comma-separated, e.g., '2,0,1,3')" );
  add_flag( "--reorder-after-ordering", reorder_after_ordering, "apply CUDD reordering even when --ordering is provided" );
  add_option( "--reorder-seed", reorder_seed, "random seed for CUDD reordering (0 = do not reseed)", true );
  add_flag( "--no-synthesis", no_synthesis, "only build BDD and count nodes, skip circuit synthesis" );
  add_flag( "--structure,-s", output_structure, "output BDD structure info (nodes per level, variable order)" );
  add_option( "--genetic_budget_scale", genetic_budget_scale, "scale both CUDD genetic population size and crossover count", true );
  add_option( "--genetic_population_scale", genetic_population_scale, "scale only CUDD genetic population size", true );
  add_option( "--genetic_xovers_scale", genetic_xovers_scale, "scale only CUDD genetic crossover count", true );
  add_flag( "--double_genetic_budget", double_genetic_budget, "legacy alias for --genetic_budget_scale 2.0" );
  add_new_option();
}

command::rules hdbs_command::validity_rules() const
{
  return {
    { [this]() { return !kfdd_filename.empty() || !pla_filename.empty() || env->store<bdd_function_t>().current_index() >= 0; },
      "either --kfdd, --pla filename or BDD in store required" }
  };
}

void hdbs_command::execute()
{
  circuit circ;
  unsigned bdd_node_count = 0;
  unsigned shared_node_count = 0;
  std::vector<unsigned> nodes_per_level;
  std::vector<unsigned> variable_order;
  std::vector<std::tuple<unsigned, unsigned, unsigned>> pair_interactions;
  std::vector<std::tuple<unsigned, unsigned, int>> local_move_effect;

  {
    properties_timer t( statistics );
    using namespace internal;
    dd graph;
    const auto resolved_genetic_budget_scale =
      double_genetic_budget && genetic_budget_scale == 1.0 ? 2.0 : genetic_budget_scale;

    if ( !kfdd_filename.empty() )
    {
      // KFDD synthesis from BLIF/PLA file
      dd_from_kfdd_settings settings;
      settings.default_decomposition = kfdd_decomposition;
      settings.reordering = kfdd_reordering;
      settings.node_count = &bdd_node_count;
      settings.shared_node_count = &shared_node_count;
      if ( output_structure )
      {
        settings.nodes_per_level = &nodes_per_level;
        settings.variable_order = &variable_order;
        settings.pair_interactions = &pair_interactions;
        settings.local_move_effect = &local_move_effect;
      }
      dd_from_kfdd( graph, kfdd_filename, settings );
    }
    else if ( !pla_filename.empty() )
    {
      // BDD synthesis from PLA file with optional custom ordering
      dd_from_bdd_settings settings;
      settings.complemented_edges = complemented_edges;
      settings.reordering = reordering;
      settings.reorder_after_ordering = reorder_after_ordering;
      settings.reorder_seed = reorder_seed;
      settings.node_count = &bdd_node_count;
      settings.shared_node_count = &shared_node_count;
      settings.genetic_budget_scale = resolved_genetic_budget_scale;
      settings.genetic_population_scale = genetic_population_scale;
      settings.genetic_xovers_scale = genetic_xovers_scale;
      if ( output_structure )
      {
        settings.nodes_per_level = &nodes_per_level;
        settings.variable_order = &variable_order;
        settings.pair_interactions = &pair_interactions;
        settings.local_move_effect = &local_move_effect;
      }

      // Parse ordering string if provided
      if ( !ordering_str.empty() )
      {
        std::vector<std::string> tokens;
        boost::split( tokens, ordering_str, boost::is_any_of( "," ) );
        for ( const auto& token : tokens )
        {
          settings.ordering.push_back( std::stoul( boost::trim_copy( token ) ) );
        }
      }

      dd_from_bdd( graph, pla_filename, settings );
    }
    else
    {
      // BDD synthesis from store
      auto& bdd = env->store<bdd_function_t>().current();
      dd_from_bdd_settings settings;
      settings.complemented_edges = complemented_edges;
      settings.reordering = reordering;
      settings.reorder_after_ordering = reorder_after_ordering;
      settings.reorder_seed = reorder_seed;
      settings.node_count = &bdd_node_count;
      settings.shared_node_count = &shared_node_count;
      settings.genetic_budget_scale = resolved_genetic_budget_scale;
      settings.genetic_population_scale = genetic_population_scale;
      settings.genetic_xovers_scale = genetic_xovers_scale;
      if ( output_structure )
      {
        settings.nodes_per_level = &nodes_per_level;
        settings.variable_order = &variable_order;
        settings.pair_interactions = &pair_interactions;
        settings.local_move_effect = &local_move_effect;
      }
      dd_from_bdd( graph, bdd, settings );
    }

    // Only synthesize circuit if not skipped
    if ( !no_synthesis )
    {
      dd_synthesis( circ, graph );
    }
  }

  std::cout << "BDD nodes:    " << bdd_node_count << std::endl;
  std::cout << "Shared nodes: " << shared_node_count << std::endl;

  if ( output_structure && !nodes_per_level.empty() )
  {
    std::cout << "Nodes per level: ";
    for ( size_t i = 0; i < nodes_per_level.size(); i++ )
    {
      std::cout << nodes_per_level[i];
      if ( i < nodes_per_level.size() - 1 ) std::cout << ",";
    }
    std::cout << std::endl;

    std::cout << "Variable order: ";
    for ( size_t i = 0; i < variable_order.size(); i++ )
    {
      std::cout << variable_order[i];
      if ( i < variable_order.size() - 1 ) std::cout << ",";
    }
    std::cout << std::endl;

    if ( !pair_interactions.empty() )
    {
      std::cout << "Interaction pairs: ";
      for ( size_t i = 0; i < pair_interactions.size(); ++i )
      {
        auto tup = pair_interactions[i];
        std::cout << std::get<0>( tup ) << "-" << std::get<1>( tup );
        if ( i < pair_interactions.size() - 1 ) std::cout << ",";
      }
      std::cout << std::endl;
    }

    if ( !local_move_effect.empty() )
    {
      std::cout << "Local swap delta: ";
      for ( size_t i = 0; i < local_move_effect.size(); ++i )
      {
        auto tup = local_move_effect[i];
        std::cout << std::get<0>( tup ) << "-" << std::get<1>( tup ) << ":" << std::get<2>( tup );
        if ( i < local_move_effect.size() - 1 ) std::cout << ",";
      }
      std::cout << std::endl;
    }
  }

  print_runtime();

  // Only store circuit if synthesis was performed
  if ( !no_synthesis )
  {
    auto& circuits = env->store<circuit>();
    extend_if_new( circuits );
    circuits.current() = circ;
  }
}

nlohmann::json hdbs_command::log() const
{
  return nlohmann::json( {{"runtime", statistics->get<double>( "runtime" )}} );
}

}

// Local Variables:
// c-basic-offset: 2
// eval: (c-set-offset 'substatement-open 0)
// eval: (c-set-offset 'innamespace 0)
// End:
