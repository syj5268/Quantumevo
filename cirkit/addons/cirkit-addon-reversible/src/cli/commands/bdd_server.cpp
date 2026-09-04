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

#include "bdd_server.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>

#include <boost/algorithm/string.hpp>

#include <cudd.h>
#include <cuddInt.h>

#include <core/io/read_blif_to_bdd.hpp>
#include <core/io/read_pla_to_bdd.hpp>

namespace cirkit
{

bdd_server_command::bdd_server_command( const environment::ptr& env )
  : cirkit_command( env, "Persistent BDD server for interactive reordering" ),
    mgr_( nullptr )
{
}

void bdd_server_command::execute()
{
  std::cout << "READY" << std::endl;
  std::cout.flush();

  std::string line;
  while ( std::getline( std::cin, line ) )
  {
    boost::trim( line );
    if ( line.empty() ) continue;

    std::string response;
    std::istringstream iss( line );
    std::string cmd;
    iss >> cmd;
    boost::to_upper( cmd );

    try
    {
      if ( cmd == "LOAD" )
      {
        std::string rest;
        std::getline( iss >> std::ws, rest );
        response = handle_load( rest );
      }
      else if ( cmd == "SWAP" )
      {
        std::string args;
        std::getline( iss >> std::ws, args );
        response = handle_swap( args );
      }
      else if ( cmd == "QUERY" )
      {
        response = handle_query();
      }
      else if ( cmd == "QUERY_PROXY" )
      {
        response = handle_query_proxy();
      }
      else if ( cmd == "QUERY_STRUCTURE" )
      {
        response = handle_query_structure();
      }
      else if ( cmd == "SHUFFLE" )
      {
        std::string args;
        std::getline( iss >> std::ws, args );
        response = handle_shuffle( args );
      }
      else if ( cmd == "SCORE_ADJ_SWAPS" )
      {
        response = handle_score_adj_swaps();
      }
      else if ( cmd == "BEST_ADJ_SWAP" )
      {
        response = handle_best_adj_swap();
      }
      else if ( cmd == "SCORE_ADJ_SWAPS_PROXY" )
      {
        response = handle_score_adj_swaps_proxy();
      }
      else if ( cmd == "BEST_ADJ_SWAP_PROXY" )
      {
        response = handle_best_adj_swap_proxy();
      }
      else if ( cmd == "GC" )
      {
        response = handle_gc();
      }
      else if ( cmd == "DEBUG_CHECK" )
      {
        response = handle_debug_check();
      }
      else if ( cmd == "QUIT" )
      {
        cleanup();
        break;
      }
      else
      {
        response = "ERROR unknown command: " + cmd;
      }
    }
    catch ( const std::exception& e )
    {
      response = std::string( "ERROR exception: " ) + e.what();
    }
    catch ( ... )
    {
      response = "ERROR unknown exception";
    }

    std::cout << response << std::endl;
    std::cout.flush();
  }
}

std::string bdd_server_command::handle_load( const std::string& args )
{
  std::istringstream iss( args );
  std::string filepath;
  std::string ordering_str;
  iss >> filepath >> ordering_str;

  if ( filepath.empty() )
  {
    return "ERROR missing filepath";
  }

  cleanup();
  loaded_filepath_ = filepath;

  std::vector<unsigned> ordering;
  if ( !ordering_str.empty() )
  {
    std::vector<std::string> tokens;
    boost::split( tokens, ordering_str, boost::is_any_of( "," ) );
    for ( const auto& token : tokens )
    {
      std::string t = boost::trim_copy( token );
      if ( !t.empty() )
      {
        ordering.push_back( std::stoul( t ) );
      }
    }
  }

  current_ordering_.clear();
  for ( const auto idx : ordering )
  {
    current_ordering_.push_back( static_cast<int>( idx ) );
  }

  try
  {
    bdd_table_ = std::make_unique<BDDTable>();

    if ( filepath.size() >= 5 && filepath.substr( filepath.size() - 5 ) == ".blif" )
    {
      if ( !ordering.empty() )
      {
        auto props = std::make_shared<properties>();
        props->set( "ordering", ordering );
        read_blif_to_bdd( *bdd_table_, filepath, props );
      }
      else
      {
        read_blif_to_bdd( *bdd_table_, filepath );
      }
    }
    else
    {
      if ( !ordering.empty() )
      {
        auto props = std::make_shared<properties>();
        props->set( "ordering", ordering );
        read_pla_to_bdd( *bdd_table_, filepath, props );
      }
      else
      {
        read_pla_to_bdd( *bdd_table_, filepath );
      }
    }

    mgr_ = bdd_table_->cudd;
    Cudd_AutodynDisable( mgr_ );

    mgr_->interact = nullptr;
    if ( cuddInitInteract( mgr_ ) == 0 )
    {
      cleanup();
      return "ERROR failed to initialize interaction matrix";
    }

    input_names_.clear();
    for ( const auto& input : bdd_table_->inputs )
    {
      input_names_.push_back( input.first );
    }

    output_names_.clear();
    for ( const auto& output : bdd_table_->outputs )
    {
      output_names_.push_back( output.first );
    }

    const int shared = compute_shared_nodes();
    return "OK " + std::to_string( shared );
  }
  catch ( const std::exception& e )
  {
    cleanup();
    return std::string( "ERROR " ) + e.what();
  }
}

std::string bdd_server_command::handle_swap( const std::string& args )
{
  if ( !mgr_ || !bdd_table_ )
  {
    return "ERROR no BDD loaded";
  }

  int level = -1;
  try
  {
    level = std::stoi( args );
  }
  catch ( ... )
  {
    return "ERROR invalid level: " + args;
  }

  const int num_vars = Cudd_ReadSize( mgr_ );
  if ( level < 0 || level >= num_vars - 1 )
  {
    return "ERROR level out of range: " + std::to_string( level );
  }

  const int result = cuddSwapInPlace( mgr_, level, level + 1 );
  if ( result == 0 )
  {
    return "ERROR swap failed at level " + std::to_string( level );
  }

  if ( level + 1 < static_cast<int>( current_ordering_.size() ) )
  {
    std::swap( current_ordering_[level], current_ordering_[level + 1] );
  }

  const int shared = compute_shared_nodes();
  return "OK " + std::to_string( shared );
}

std::string bdd_server_command::handle_query()
{
  if ( !mgr_ )
  {
    return "ERROR no BDD loaded";
  }

  return "OK " + std::to_string( compute_shared_nodes() );
}

std::string bdd_server_command::handle_query_proxy()
{
  if ( !mgr_ )
  {
    return "ERROR no BDD loaded";
  }

  return "OK " + std::to_string( compute_proxy_score() );
}

std::string bdd_server_command::handle_query_structure()
{
  if ( !mgr_ )
  {
    return "ERROR no BDD loaded";
  }

  const int num_vars = Cudd_ReadSize( mgr_ );
  const int shared = compute_shared_nodes();

  std::ostringstream json;
  json << "{";
  json << "\"shared_nodes\":" << shared;
  json << ",\"nodes_per_level\":[";
  for ( int level = 0; level < num_vars; ++level )
  {
    if ( level > 0 ) json << ",";
    json << mgr_->subtables[level].keys;
  }
  json << "]";

  json << ",\"variable_order\":[";
  for ( int level = 0; level < num_vars; ++level )
  {
    if ( level > 0 ) json << ",";
    json << mgr_->invperm[level];
  }
  json << "]";

  json << ",\"input_names\":[";
  for ( size_t i = 0; i < input_names_.size(); ++i )
  {
    if ( i > 0 ) json << ",";
    json << "\"" << input_names_[i] << "\"";
  }
  json << "]";

  if ( mgr_->interact != nullptr )
  {
    json << ",\"pair_interactions\":[";
    bool first = true;
    for ( int vi = 0; vi < num_vars; ++vi )
    {
      for ( int vj = vi + 1; vj < num_vars; ++vj )
      {
        if ( cuddTestInteract( mgr_, vi, vj ) )
        {
          if ( !first ) json << ",";
          first = false;
          json << "[" << vi << "," << vj << "]";
        }
      }
    }
    json << "]";
  }

  json << "}";
  return "OK " + json.str();
}

std::string bdd_server_command::handle_shuffle( const std::string& args )
{
  if ( !mgr_ )
  {
    return "ERROR no BDD loaded";
  }

  std::vector<int> invperm;
  std::vector<std::string> tokens;
  boost::split( tokens, args, boost::is_any_of( "," ) );
  for ( const auto& t : tokens )
  {
    std::string v = boost::trim_copy( t );
    if ( !v.empty() )
    {
      try { invperm.push_back( std::stoi( v ) ); }
      catch ( ... ) { return "ERROR invalid integer in shuffle list"; }
    }
  }

  if ( static_cast<int>( invperm.size() ) != Cudd_ReadSize( mgr_ ) )
  {
    return "ERROR shuffle size mismatch";
  }

  if ( mgr_->interact == nullptr ) cuddInitInteract( mgr_ );

  const int ok = Cudd_ShuffleHeap( mgr_, invperm.data() );
  if ( ok == 0 )
  {
    return "ERROR shuffle failed";
  }

  current_ordering_ = invperm;
  return "OK " + std::to_string( compute_shared_nodes() );
}

std::string bdd_server_command::handle_score_adj_swaps()
{
  if ( !mgr_ || !bdd_table_ )
  {
    return "ERROR no BDD loaded";
  }

  const int num_vars = Cudd_ReadSize( mgr_ );
  const int base_shared = compute_shared_nodes();

  std::ostringstream json;
  json << "{";
  json << "\"base_shared_nodes\":" << base_shared;
  json << ",\"candidates\":[";

  for ( int level = 0; level < num_vars - 1; ++level )
  {
    std::vector<int> cand = current_ordering_;
    std::swap( cand[level], cand[level + 1] );
    const int cand_shared = evaluate_order_exact( cand );

    if ( level > 0 ) json << ",";
    json << "{";
    json << "\"level\":" << level;
    json << ",\"shared_nodes\":" << cand_shared;
    json << ",\"delta\":" << ( cand_shared - base_shared );
    json << "}";
  }

  json << "]}";
  return "OK " + json.str();
}

std::string bdd_server_command::handle_best_adj_swap()
{
  if ( !mgr_ || !bdd_table_ )
  {
    return "ERROR no BDD loaded";
  }

  const int num_vars = Cudd_ReadSize( mgr_ );
  const int base_shared = compute_shared_nodes();

  int best_level = -1;
  int best_shared = base_shared;

  for ( int level = 0; level < num_vars - 1; ++level )
  {
    std::vector<int> cand = current_ordering_;
    std::swap( cand[level], cand[level + 1] );
    const int cand_shared = evaluate_order_exact( cand );

    if ( best_level < 0 || cand_shared < best_shared )
    {
      best_level = level;
      best_shared = cand_shared;
    }
  }

  std::ostringstream json;
  json << "{";
  json << "\"base_shared_nodes\":" << base_shared;
  json << ",\"level\":" << best_level;
  json << ",\"shared_nodes\":" << best_shared;
  json << ",\"delta\":" << ( best_shared - base_shared );
  json << "}";
  return "OK " + json.str();
}

std::string bdd_server_command::handle_score_adj_swaps_proxy()
{
  if ( !mgr_ || !bdd_table_ )
  {
    return "ERROR no BDD loaded";
  }

  const int num_vars = Cudd_ReadSize( mgr_ );
  const auto base_proxy = compute_proxy_score();

  std::ostringstream json;
  json << "{";
  json << "\"base_proxy_score\":" << base_proxy;
  json << ",\"candidates\":[";

  for ( int level = 0; level < num_vars - 1; ++level )
  {
    const auto cand_proxy = estimate_adjacent_swap_proxy_score( level );
    if ( level > 0 ) json << ",";
    json << "{";
    json << "\"level\":" << level;
    json << ",\"proxy_score\":" << cand_proxy;
    json << ",\"delta\":" << ( cand_proxy - base_proxy );
    json << "}";
  }

  json << "]}";
  return "OK " + json.str();
}

std::string bdd_server_command::handle_best_adj_swap_proxy()
{
  if ( !mgr_ || !bdd_table_ )
  {
    return "ERROR no BDD loaded";
  }

  const int num_vars = Cudd_ReadSize( mgr_ );
  const auto base_proxy = compute_proxy_score();

  int best_level = -1;
  long long best_proxy = base_proxy;

  for ( int level = 0; level < num_vars - 1; ++level )
  {
    const auto cand_proxy = estimate_adjacent_swap_proxy_score( level );
    if ( best_level < 0 || cand_proxy < best_proxy )
    {
      best_level = level;
      best_proxy = cand_proxy;
    }
  }

  std::ostringstream json;
  json << "{";
  json << "\"base_proxy_score\":" << base_proxy;
  json << ",\"level\":" << best_level;
  json << ",\"proxy_score\":" << best_proxy;
  json << ",\"delta\":" << ( best_proxy - base_proxy );
  json << "}";
  return "OK " + json.str();
}

std::string bdd_server_command::handle_gc()
{
  if ( !mgr_ )
  {
    return "ERROR no BDD loaded";
  }

  cuddGarbageCollect( mgr_, 1 );
  return "OK " + std::to_string( compute_shared_nodes() );
}

std::string bdd_server_command::handle_debug_check()
{
  if ( !mgr_ )
  {
    return "ERROR no BDD loaded";
  }

  const int res = Cudd_DebugCheck( mgr_ );
  return res == 0 ? "OK" : "ERROR debug_check_failed";
}

int bdd_server_command::compute_shared_nodes()
{
  if ( !bdd_table_ || bdd_table_->outputs.empty() )
  {
    return 0;
  }

  std::vector<DdNode*> output_nodes;
  for ( const auto& output : bdd_table_->outputs )
  {
    output_nodes.push_back( output.second );
  }

  return Cudd_SharingSize( output_nodes.data(), output_nodes.size() );
}

int bdd_server_command::compute_shared_nodes( const BDDTable& table ) const
{
  if ( table.outputs.empty() )
  {
    return 0;
  }

  std::vector<DdNode*> output_nodes;
  for ( const auto& output : table.outputs )
  {
    output_nodes.push_back( output.second );
  }

  return Cudd_SharingSize( output_nodes.data(), output_nodes.size() );
}

long long bdd_server_command::compute_pair_proxy_weight( int var_a, int var_b ) const
{
  if ( !mgr_ || !cuddTestInteract( mgr_, var_a, var_b ) )
  {
    return 0;
  }

  const int level_a = mgr_->perm[var_a];
  const int level_b = mgr_->perm[var_b];
  const int isolated_a = mgr_->vars[var_a]->ref == 1;
  const int isolated_b = mgr_->vars[var_b]->ref == 1;
  const long long weight_a = std::max<long long>( 1, static_cast<long long>( mgr_->subtables[level_a].keys ) - isolated_a );
  const long long weight_b = std::max<long long>( 1, static_cast<long long>( mgr_->subtables[level_b].keys ) - isolated_b );
  return std::min( weight_a, weight_b );
}

long long bdd_server_command::compute_proxy_score() const
{
  if ( !mgr_ )
  {
    return 0;
  }

  const int num_vars = Cudd_ReadSize( mgr_ );
  long long total = 0;
  for ( int var_a = 0; var_a < num_vars; ++var_a )
  {
    for ( int var_b = var_a + 1; var_b < num_vars; ++var_b )
    {
      const auto weight = compute_pair_proxy_weight( var_a, var_b );
      if ( weight == 0 ) continue;
      const long long distance = std::llabs(
          static_cast<long long>( mgr_->perm[var_a] ) -
          static_cast<long long>( mgr_->perm[var_b] ) );
      total += weight * distance;
    }
  }
  return total;
}

long long bdd_server_command::estimate_adjacent_swap_proxy_score( int level ) const
{
  if ( !mgr_ )
  {
    return 0;
  }

  const int num_vars = Cudd_ReadSize( mgr_ );
  if ( level < 0 || level >= num_vars - 1 )
  {
    return compute_proxy_score();
  }

  const int var_a = mgr_->invperm[level];
  const int var_b = mgr_->invperm[level + 1];
  const long long base = compute_proxy_score();
  long long delta = 0;

  for ( int other = 0; other < num_vars; ++other )
  {
    if ( other == var_a || other == var_b ) continue;

    const int other_level = mgr_->perm[other];
    const auto weight_a = compute_pair_proxy_weight( var_a, other );
    if ( weight_a != 0 )
    {
      delta += ( other_level <= level ) ? weight_a : -weight_a;
    }

    const auto weight_b = compute_pair_proxy_weight( var_b, other );
    if ( weight_b != 0 )
    {
      delta += ( other_level <= level ) ? -weight_b : weight_b;
    }
  }

  return base + delta;
}

int bdd_server_command::evaluate_order_exact( const std::vector<int>& ordering ) const
{
  if ( loaded_filepath_.empty() )
  {
    throw std::runtime_error( "no loaded filepath for exact evaluation" );
  }

  auto temp_table = std::make_unique<BDDTable>();
  std::vector<unsigned> unsigned_ordering;
  unsigned_ordering.reserve( ordering.size() );
  for ( const auto idx : ordering )
  {
    unsigned_ordering.push_back( static_cast<unsigned>( idx ) );
  }

  auto props = std::make_shared<properties>();
  props->set( "ordering", unsigned_ordering );

  if ( loaded_filepath_.size() >= 5 && loaded_filepath_.substr( loaded_filepath_.size() - 5 ) == ".blif" )
  {
    read_blif_to_bdd( *temp_table, loaded_filepath_, props );
  }
  else
  {
    read_pla_to_bdd( *temp_table, loaded_filepath_, props );
  }

  return compute_shared_nodes( *temp_table );
}

void bdd_server_command::cleanup()
{
  bdd_table_.reset();
  mgr_ = nullptr;
  current_ordering_.clear();
  input_names_.clear();
  output_names_.clear();
  loaded_filepath_.clear();
}

}
