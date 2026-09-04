/* Read BLIF to BDD via Direct Parsing (Yosys Compatible)
 * Features:
 * 1. Supports Yosys generated names ($abc$123, $true, $false)
 * 2. Builds CUDD BDD directly (No PUMA/KFDD dependency)
 * 3. Supports Custom Variable Ordering (for AI experiments)
 */

#include "read_blif_to_bdd.hpp"

#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <map>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <random>
#include <unordered_map>

#include <cudd.h>
#include <core/utils/timer.hpp>
#include <core/properties.hpp>
#include <boost/algorithm/string.hpp>

namespace cirkit
{

// split helper
static std::vector<std::string> split_line(const std::string& str)
{
  std::vector<std::string> tokens;
  std::stringstream ss(str);
  std::string token;
  while ( ss >> token ) tokens.push_back( token );
  return tokens;
}

struct func3_gate_info
{
  std::vector<std::string> inputs;
  std::string output;
};

struct func3_blif_structure
{
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::vector<func3_gate_info> gates;
};

static void append_tokens_without_backslash(
    const std::vector<std::string>& tokens,
    std::size_t start,
    std::vector<std::string>& out )
{
  for ( auto i = start; i < tokens.size(); ++i )
  {
    if ( tokens[i] == "\\" ) continue;
    out.push_back( tokens[i] );
  }
}

static bool parse_blif_structure_for_func3(
    const std::string& filename,
    func3_blif_structure& structure )
{
  std::ifstream in( filename );
  if ( !in.is_open() )
  {
    return false;
  }

  std::string line;
  bool parsing_inputs = false;
  bool parsing_outputs = false;

  while ( std::getline( in, line ) )
  {
    const auto comment_pos = line.find( '#' );
    if ( comment_pos != std::string::npos ) line = line.substr( 0u, comment_pos );
    boost::trim( line );
    if ( line.empty() ) continue;

    const auto tokens = split_line( line );
    if ( tokens.empty() ) continue;

    if ( parsing_inputs && tokens[0][0] != '.' )
    {
      append_tokens_without_backslash( tokens, 0u, structure.inputs );
      if ( line.back() != '\\' ) parsing_inputs = false;
      continue;
    }

    if ( parsing_outputs && tokens[0][0] != '.' )
    {
      append_tokens_without_backslash( tokens, 0u, structure.outputs );
      if ( line.back() != '\\' ) parsing_outputs = false;
      continue;
    }

    if ( tokens[0] == ".inputs" )
    {
      parsing_inputs = true;
      parsing_outputs = false;
      append_tokens_without_backslash( tokens, 1u, structure.inputs );
      if ( line.back() != '\\' ) parsing_inputs = false;
    }
    else if ( tokens[0] == ".outputs" )
    {
      parsing_inputs = false;
      parsing_outputs = true;
      append_tokens_without_backslash( tokens, 1u, structure.outputs );
      if ( line.back() != '\\' ) parsing_outputs = false;
    }
    else if ( tokens[0] == ".names" && tokens.size() >= 2u )
    {
      func3_gate_info gate;
      gate.output = tokens.back();
      for ( auto i = 1u; i + 1u < tokens.size(); ++i )
      {
        gate.inputs.push_back( tokens[i] );
      }
      structure.gates.push_back( gate );
    }
    else if ( tokens[0] == ".end" )
    {
      break;
    }
  }

  return !structure.inputs.empty();
}

static int limited_factorial( int n, int limit )
{
  int value = 1;
  for ( auto i = 2; i <= n; ++i )
  {
    if ( value > limit / i )
    {
      return limit;
    }
    value *= i;
  }
  return std::min( value, limit );
}

static int block_coop_score(
    const std::vector<int>& block,
    const std::vector<std::unordered_map<int, int>>& coop )
{
  int score = 0;
  for ( const auto a : block )
  {
    for ( const auto b : block )
    {
      if ( a == b ) continue;
      const auto it = coop[a].find( b );
      if ( it != coop[a].end() )
      {
        score += it->second;
      }
    }
  }
  return score;
}

class python_mt19937
{
public:
  explicit python_mt19937( uint32_t seed )
  {
    std::array<uint32_t, 1u> key = {{seed}};
    init_by_array( key.data(), key.size() );
  }

  template<typename T>
  void shuffle( std::vector<T>& values )
  {
    if ( values.size() < 2u )
    {
      return;
    }

    for ( auto i = static_cast<int>( values.size() ) - 1; i > 0; --i )
    {
      const auto j = static_cast<int>( randbelow( static_cast<uint64_t>( i ) + 1u ) );
      std::swap( values[i], values[j] );
    }
  }

private:
  static constexpr auto n = 624;
  static constexpr auto m = 397;
  static constexpr uint32_t matrix_a = 0x9908b0dfU;
  static constexpr uint32_t upper_mask = 0x80000000U;
  static constexpr uint32_t lower_mask = 0x7fffffffU;

  std::array<uint32_t, n> mt = {};
  int index = n + 1;

  void init_genrand( uint32_t seed )
  {
    mt[0] = seed;
    for ( index = 1; index < n; ++index )
    {
      mt[index] = 1812433253U * ( mt[index - 1] ^ ( mt[index - 1] >> 30 ) ) + static_cast<uint32_t>( index );
    }
  }

  void init_by_array( const uint32_t* key, std::size_t key_length )
  {
    init_genrand( 19650218U );

    auto i = 1;
    auto j = 0u;
    auto k = ( n > static_cast<int>( key_length ) ) ? n : static_cast<int>( key_length );

    for ( ; k != 0; --k )
    {
      mt[i] = ( mt[i] ^ ( ( mt[i - 1] ^ ( mt[i - 1] >> 30 ) ) * 1664525U ) ) + key[j] + static_cast<uint32_t>( j );
      ++i;
      ++j;
      if ( i >= n )
      {
        mt[0] = mt[n - 1];
        i = 1;
      }
      if ( j >= key_length )
      {
        j = 0u;
      }
    }

    for ( k = n - 1; k != 0; --k )
    {
      mt[i] = ( mt[i] ^ ( ( mt[i - 1] ^ ( mt[i - 1] >> 30 ) ) * 1566083941U ) ) - static_cast<uint32_t>( i );
      ++i;
      if ( i >= n )
      {
        mt[0] = mt[n - 1];
        i = 1;
      }
    }

    mt[0] = 0x80000000U;
  }

  uint32_t genrand_uint32()
  {
    static const uint32_t mag01[2] = {0x0U, matrix_a};
    uint32_t y;

    if ( index >= n )
    {
      auto kk = 0;
      for ( ; kk < n - m; ++kk )
      {
        y = ( mt[kk] & upper_mask ) | ( mt[kk + 1] & lower_mask );
        mt[kk] = mt[kk + m] ^ ( y >> 1 ) ^ mag01[y & 0x1U];
      }
      for ( ; kk < n - 1; ++kk )
      {
        y = ( mt[kk] & upper_mask ) | ( mt[kk + 1] & lower_mask );
        mt[kk] = mt[kk + ( m - n )] ^ ( y >> 1 ) ^ mag01[y & 0x1U];
      }
      y = ( mt[n - 1] & upper_mask ) | ( mt[0] & lower_mask );
      mt[n - 1] = mt[m - 1] ^ ( y >> 1 ) ^ mag01[y & 0x1U];
      index = 0;
    }

    y = mt[index++];
    y ^= ( y >> 11 );
    y ^= ( y << 7 ) & 0x9d2c5680U;
    y ^= ( y << 15 ) & 0xefc60000U;
    y ^= ( y >> 18 );
    return y;
  }

  uint64_t getrandbits( int bits )
  {
    if ( bits <= 0 )
    {
      return 0u;
    }

    if ( bits <= 32 )
    {
      return static_cast<uint64_t>( genrand_uint32() >> ( 32 - bits ) );
    }

    uint64_t value = 0u;
    auto remaining = bits;
    while ( remaining > 0 )
    {
      const auto take = std::min( 32, remaining );
      const auto word = genrand_uint32() >> ( 32 - take );
      value = ( value << take ) | static_cast<uint64_t>( word );
      remaining -= take;
    }
    return value;
  }

  uint64_t randbelow( uint64_t upper )
  {
    if ( upper <= 1u )
    {
      return 0u;
    }

    auto bits = 0;
    auto tmp = upper - 1u;
    while ( tmp > 0u )
    {
      ++bits;
      tmp >>= 1u;
    }

    auto candidate = getrandbits( bits );
    while ( candidate >= upper )
    {
      candidate = getrandbits( bits );
    }
    return candidate;
  }
};

static std::vector<unsigned> compute_func3_stage1_order(
    const func3_blif_structure& structure,
    unsigned seed )
{
  const auto n = static_cast<int>( structure.inputs.size() );
  std::vector<unsigned> identity_order( structure.inputs.size() );
  for ( auto i = 0u; i < identity_order.size(); ++i )
  {
    identity_order[i] = i;
  }
  if ( n < 2 )
  {
    return identity_order;
  }

  std::unordered_map<std::string, int> node_to_id;
  std::vector<std::vector<int>> adj;
  std::vector<int> degree;
  std::vector<int> out_degree;
  std::vector<char> is_gate;

  auto get_or_add_node = [&]( const std::string& name ) {
    const auto it = node_to_id.find( name );
    if ( it != node_to_id.end() )
    {
      return it->second;
    }
    const auto id = static_cast<int>( adj.size() );
    node_to_id.insert( std::make_pair( name, id ) );
    adj.push_back( std::vector<int>() );
    degree.push_back( 0 );
    out_degree.push_back( 0 );
    is_gate.push_back( 0 );
    return id;
  };

  std::vector<int> input_ids( structure.inputs.size() );
  for ( auto i = 0u; i < structure.inputs.size(); ++i )
  {
    input_ids[i] = get_or_add_node( structure.inputs[i] );
  }

  std::unordered_map<std::string, int> input_pos;
  for ( auto i = 0u; i < structure.inputs.size(); ++i )
  {
    input_pos.insert( std::make_pair( structure.inputs[i], static_cast<int>( i ) ) );
  }

  int edge_count = 0;
  std::vector<std::unordered_map<int, int>> coop( structure.inputs.size() );

  for ( const auto& gate : structure.gates )
  {
    const auto out = get_or_add_node( gate.output );
    is_gate[out] = 1;

    std::vector<int> gate_primary_inputs;
    for ( const auto& input_name : gate.inputs )
    {
      const auto in = get_or_add_node( input_name );
      adj[in].push_back( out );
      ++degree[in];
      ++degree[out];
      ++out_degree[in];
      ++edge_count;

      const auto it = input_pos.find( input_name );
      if ( it != input_pos.end() )
      {
        gate_primary_inputs.push_back( it->second );
      }
    }

    for ( auto i = 0u; i < gate_primary_inputs.size(); ++i )
    {
      for ( auto j = i + 1u; j < gate_primary_inputs.size(); ++j )
      {
        const auto a = gate_primary_inputs[i];
        const auto b = gate_primary_inputs[j];
        ++coop[a][b];
        ++coop[b][a];
      }
    }
  }

  std::vector<int> fan_out( structure.inputs.size(), 0 );
  std::vector<int> gate_downstream( structure.inputs.size(), 0 );
  std::vector<int> reconvergence( structure.inputs.size(), 0 );

  for ( auto i = 0u; i < structure.inputs.size(); ++i )
  {
    const auto input_id = input_ids[i];
    fan_out[i] = out_degree[input_id];

    std::vector<char> visited( adj.size(), 0 );
    std::deque<int> queue;
    visited[input_id] = 1;

    for ( const auto succ : adj[input_id] )
    {
      if ( visited[succ] ) continue;
      visited[succ] = 1;
      queue.push_back( succ );
    }

    while ( !queue.empty() )
    {
      const auto current = queue.front();
      queue.pop_front();
      if ( is_gate[current] )
      {
        ++gate_downstream[i];
      }
      for ( const auto succ : adj[current] )
      {
        if ( visited[succ] ) continue;
        visited[succ] = 1;
        queue.push_back( succ );
      }
    }

    if ( adj[input_id].size() > 1u )
    {
      std::vector<int> reach_count( adj.size(), 0 );
      for ( const auto succ_root : adj[input_id] )
      {
        std::vector<char> local_visited( adj.size(), 0 );
        std::deque<int> local_queue;
        local_queue.push_back( succ_root );
        local_visited[succ_root] = 1;

        while ( !local_queue.empty() )
        {
          const auto current = local_queue.front();
          local_queue.pop_front();
          ++reach_count[current];
          for ( const auto succ : adj[current] )
          {
            if ( local_visited[succ] ) continue;
            local_visited[succ] = 1;
            local_queue.push_back( succ );
          }
        }
      }

      reconvergence[i] = static_cast<int>(
          std::count_if( reach_count.begin(), reach_count.end(),
                         []( int count ) { return count > 1; } ) );
    }
  }

  const auto max_fan = std::max( 1, *std::max_element( fan_out.begin(), fan_out.end() ) );
  const auto max_down = std::max( 1, *std::max_element( gate_downstream.begin(), gate_downstream.end() ) );
  const auto max_rec = std::max( 1, *std::max_element( reconvergence.begin(), reconvergence.end() ) );
  const auto norm_deg = std::max( 1, edge_count );

  std::vector<double> base( structure.inputs.size(), 0.0 );
  for ( auto i = 0u; i < structure.inputs.size(); ++i )
  {
    const auto fan = static_cast<double>( fan_out[i] ) / static_cast<double>( max_fan );
    const auto down = static_cast<double>( gate_downstream[i] ) / static_cast<double>( max_down );
    const auto rec = static_cast<double>( reconvergence[i] ) / static_cast<double>( max_rec );
    const auto deg = static_cast<double>( degree[input_ids[i]] ) / static_cast<double>( norm_deg );
    base[i] = 0.5 * fan + 0.2 * down + 0.2 * rec + 0.1 * deg;
  }

  auto coop_sum = [&]( int idx ) {
    int sum = 0;
    for ( const auto& entry : coop[idx] )
    {
      sum += entry.second;
    }
    return sum;
  };

  std::vector<int> order;
  order.reserve( structure.inputs.size() );
  std::vector<char> remaining( structure.inputs.size(), 1 );

  auto best_start = 0;
  for ( auto i = 1; i < n; ++i )
  {
    if ( base[i] > base[best_start] )
    {
      best_start = i;
    }
    else if ( base[i] == base[best_start] && coop_sum( i ) > coop_sum( best_start ) )
    {
      best_start = i;
    }
  }

  order.push_back( best_start );
  remaining[best_start] = 0;

  while ( static_cast<int>( order.size() ) < n )
  {
    auto best = -1;
    auto best_score = -std::numeric_limits<double>::infinity();
    for ( auto candidate = 0; candidate < n; ++candidate )
    {
      if ( !remaining[candidate] ) continue;

      int link = 0;
      for ( const auto placed : order )
      {
        const auto it = coop[candidate].find( placed );
        if ( it != coop[candidate].end() )
        {
          link += it->second;
        }
      }

      const auto score = base[candidate] + 1.5 * static_cast<double>( link );
      if ( score > best_score )
      {
        best = candidate;
        best_score = score;
      }
    }

    if ( best < 0 ) break;
    order.push_back( best );
    remaining[best] = 0;
  }

  python_mt19937 rng( seed == 0u ? 42u : seed );
  const auto win = std::max( 4, n / 15 );
  const auto step = std::max( 1, win / 3 );

  for ( auto pass = 0; pass < 2; ++pass )
  {
    auto start = 0;
    while ( start + win <= n )
    {
      std::vector<int> best_block( order.begin() + start, order.begin() + start + win );
      auto best_value = block_coop_score( best_block, coop );
      const auto trials = limited_factorial( win, 20 );

      for ( auto trial = 0; trial < trials; ++trial )
      {
        auto candidate = std::vector<int>( order.begin() + start, order.begin() + start + win );
        rng.shuffle( candidate );
        const auto value = block_coop_score( candidate, coop );
        if ( value > best_value )
        {
          best_value = value;
          best_block = candidate;
        }
      }

      std::copy( best_block.begin(), best_block.end(), order.begin() + start );
      start += step;
    }
  }

  std::vector<unsigned> ordering;
  ordering.reserve( order.size() );
  for ( const auto idx : order )
  {
    ordering.push_back( static_cast<unsigned>( idx ) );
  }
  return ordering;
}

bool read_blif_to_bdd( BDDTable& bdd, const std::string& filename,
                       const properties::ptr& settings, const properties::ptr& statistics )
{
  properties_timer t( statistics );

  // ordering from settings (optional)
  std::vector<unsigned> ordering;
  auto func3_stage1 = false;
  auto func3_stage1_seed = 42u;
  if ( settings )
  {
    ordering = get( settings, "ordering", std::vector<unsigned>() );
    func3_stage1 = get( settings, "func3_stage1", false );
    func3_stage1_seed = get( settings, "func3_stage1_seed", 42u );
  }

  if ( ordering.empty() && func3_stage1 )
  {
    func3_blif_structure structure;
    if ( parse_blif_structure_for_func3( filename, structure ) )
    {
      ordering = compute_func3_stage1_order( structure, func3_stage1_seed );
    }
    else
    {
      std::cerr << "[read_blif_to_bdd] func3 stage1 parse failed for " << filename << std::endl;
    }
  }

  std::ifstream in( filename );
  if ( !in.is_open() )
  {
    std::cerr << "[read_blif_to_bdd] Cannot open BLIF: " << filename << std::endl;
    return false;
  }

  if ( !bdd.cudd )
  {
    bdd.cudd = Cudd_Init( 0, 0, CUDD_UNIQUE_SLOTS, CUDD_CACHE_SLOTS, 0 );
  }

  Cudd_AutodynDisable( bdd.cudd );

  std::map<std::string, DdNode*> wires;

  DdNode* bdd_one = Cudd_ReadOne( bdd.cudd ); Cudd_Ref( bdd_one );
  DdNode* bdd_zero = Cudd_ReadLogicZero( bdd.cudd ); Cudd_Ref( bdd_zero );

  wires["$true"]  = bdd_one;
  wires["$false"] = bdd_zero;
  wires["$undef"] = bdd_zero;

  std::string line;
  bool parsing_inputs = false;
  bool parsing_outputs = false;
  std::vector<std::string> input_labels;

  struct names_block
  {
    std::vector<std::string> inputs;
    std::string output;
    std::vector<std::pair<std::string, std::string>> rows;
  };
  std::vector<names_block> names_blocks;
  auto close_names = [&]()
  {
    if ( !names_blocks.empty() && names_blocks.back().output.empty() )
    {
      names_blocks.pop_back();
    }
  };

  while ( std::getline( in, line ) )
  {
    size_t comment_pos = line.find('#');
    if ( comment_pos != std::string::npos ) line = line.substr( 0, comment_pos );
    boost::trim( line );
    if ( line.empty() ) continue;

    auto tokens = split_line( line );
    if ( tokens.empty() ) continue;

    // Check for continuation of .inputs or .outputs
    if ( parsing_inputs && tokens[0][0] != '.' )
    {
      for ( size_t i = 0; i < tokens.size(); ++i )
      {
        if ( tokens[i] == "\\" ) continue;
        input_labels.push_back( tokens[i] );
        DdNode* var = Cudd_bddNewVar( bdd.cudd ); Cudd_Ref( var );
        wires[tokens[i]] = var;
        bdd.inputs.push_back( std::make_pair( tokens[i], var ) );
      }
      // Check if line ends with backslash (continuation)
      if ( line.back() != '\\' )
      {
        parsing_inputs = false;
        // Apply ordering after all inputs are read
        if ( !ordering.empty() && ordering.size() == input_labels.size() )
        {
          std::vector<int> p( ordering.begin(), ordering.end() );
          Cudd_ShuffleHeap( bdd.cudd, p.data() );
        }
      }
      continue;
    }

    if ( parsing_outputs && tokens[0][0] != '.' )
    {
      for ( size_t i = 0; i < tokens.size(); ++i )
      {
        if ( tokens[i] == "\\" ) continue;
        bdd.outputs.push_back( std::make_pair( tokens[i], (DdNode*)nullptr ) );
      }
      if ( line.back() != '\\' )
      {
        parsing_outputs = false;
      }
      continue;
    }

    if ( tokens[0] == ".model" ) { close_names(); continue; }

    else if ( tokens[0] == ".inputs" )
    {
      close_names();
      parsing_inputs = true;
      parsing_outputs = false;
      for ( size_t i = 1; i < tokens.size(); ++i )
      {
        if ( tokens[i] == "\\" ) continue;
        input_labels.push_back( tokens[i] );
        DdNode* var = Cudd_bddNewVar( bdd.cudd ); Cudd_Ref( var );
        wires[tokens[i]] = var;
        bdd.inputs.push_back( std::make_pair( tokens[i], var ) );
      }

      // Check if line ends with backslash (continuation)
      if ( line.back() != '\\' )
      {
        parsing_inputs = false;
        if ( !ordering.empty() && ordering.size() == input_labels.size() )
        {
          std::vector<int> p( ordering.begin(), ordering.end() );
          Cudd_ShuffleHeap( bdd.cudd, p.data() );
        }
      }
    }

    else if ( tokens[0] == ".outputs" )
    {
      close_names();
      parsing_inputs = false;
      parsing_outputs = true;
      for ( size_t i = 1; i < tokens.size(); ++i )
      {
        if ( tokens[i] == "\\" ) continue;
        bdd.outputs.push_back( std::make_pair( tokens[i], (DdNode*)nullptr ) );
      }
      if ( line.back() != '\\' )
      {
        parsing_outputs = false;
      }
    }

    else if ( tokens[0] == ".names" )
    {
      close_names();
      names_block block;
      for ( size_t i = 1; i + 1 < tokens.size(); ++i )
      {
        block.inputs.push_back( tokens[i] );
      }
      block.output = tokens.back();
      names_blocks.push_back( block );
    }

    else if ( tokens[0] == ".end" )
    {
      close_names();
      break;
    }

    else
    {
      if ( !names_blocks.empty() )
      {
        std::string logic_part = tokens[0];
        std::string result_part = ( tokens.size() > 1 ) ? tokens[1] : "1";
        if ( result_part == "1" || result_part == "0" )
        {
          names_blocks.back().rows.push_back( std::make_pair( logic_part, result_part ) );
        }
      }
    }
  }

  std::vector<bool> processed( names_blocks.size(), false );
  auto processed_count = 0u;
  while ( processed_count < names_blocks.size() )
  {
    auto progressed = false;
    for ( auto block_index = 0u; block_index < names_blocks.size(); ++block_index )
    {
      if ( processed[block_index] ) continue;

      const auto& block = names_blocks[block_index];
      auto ready = true;
      for ( const auto& input : block.inputs )
      {
        if ( wires.find( input ) == wires.end() )
        {
          ready = false;
          break;
        }
      }
      if ( !ready ) continue;

      DdNode* on_set_bdd = bdd_zero; Cudd_Ref( on_set_bdd );
      DdNode* off_set_bdd = bdd_zero; Cudd_Ref( off_set_bdd );
      auto has_on_terms = false;
      auto has_off_terms = false;

      for ( const auto& row : block.rows )
      {
        const auto& logic_part = row.first;
        const auto& result_part = row.second;

        DdNode* cube = bdd_one; Cudd_Ref( cube );
        for ( size_t i = 0; i < logic_part.size(); ++i )
        {
          if ( i >= block.inputs.size() ) break;
          const auto val = logic_part[i];
          if ( val == '-' ) continue;

          DdNode* var_node = wires[block.inputs[i]];
          DdNode* tmp = nullptr;
          if ( val == '1' )
          {
            tmp = Cudd_bddAnd( bdd.cudd, cube, var_node );
          }
          else if ( val == '0' )
          {
            tmp = Cudd_bddAnd( bdd.cudd, cube, Cudd_Not( var_node ) );
          }
          else
          {
            continue;
          }

          Cudd_Ref( tmp );
          Cudd_RecursiveDeref( bdd.cudd, cube );
          cube = tmp;
        }

        if ( result_part == "1" )
        {
          has_on_terms = true;
          DdNode* new_on = Cudd_bddOr( bdd.cudd, on_set_bdd, cube );
          Cudd_Ref( new_on );
          Cudd_RecursiveDeref( bdd.cudd, on_set_bdd );
          on_set_bdd = new_on;
        }
        else if ( result_part == "0" )
        {
          has_off_terms = true;
          DdNode* new_off = Cudd_bddOr( bdd.cudd, off_set_bdd, cube );
          Cudd_Ref( new_off );
          Cudd_RecursiveDeref( bdd.cudd, off_set_bdd );
          off_set_bdd = new_off;
        }
        Cudd_RecursiveDeref( bdd.cudd, cube );
      }

      DdNode* fn = nullptr;
      if ( has_on_terms )
      {
        DdNode* current_out = wires.count( block.output ) ? wires[block.output] : bdd_zero;
        fn = Cudd_bddOr( bdd.cudd, current_out, on_set_bdd );
        Cudd_Ref( fn );
      }
      else if ( has_off_terms )
      {
        fn = Cudd_Not( off_set_bdd );
        Cudd_Ref( fn );
      }
      else
      {
        fn = bdd_zero;
        Cudd_Ref( fn );
      }

      if ( wires.count( block.output ) )
      {
        Cudd_RecursiveDeref( bdd.cudd, wires[block.output] );
      }
      wires[block.output] = fn;

      Cudd_RecursiveDeref( bdd.cudd, on_set_bdd );
      Cudd_RecursiveDeref( bdd.cudd, off_set_bdd );

      processed[block_index] = true;
      ++processed_count;
      progressed = true;
    }

    if ( !progressed )
    {
      for ( auto block_index = 0u; block_index < names_blocks.size(); ++block_index )
      {
        if ( processed[block_index] ) continue;
        for ( const auto& input : names_blocks[block_index].inputs )
        {
          if ( wires.find( input ) == wires.end() )
          {
            std::cerr << "[read_blif_to_bdd] unresolved BLIF wire '" << input
                      << "' for output '" << names_blocks[block_index].output
                      << "' in " << filename << std::endl;
            break;
          }
        }
        break;
      }
      for ( auto& kv : wires )
        if ( kv.second ) Cudd_RecursiveDeref( bdd.cudd, kv.second );
      Cudd_RecursiveDeref( bdd.cudd, bdd_one );
      Cudd_RecursiveDeref( bdd.cudd, bdd_zero );
      return false;
    }
  }

  for ( auto& out_pair : bdd.outputs )
  {
    auto out_name = out_pair.first;
    if ( wires.count( out_name ) )
    {
      out_pair.second = wires[out_name];
      Cudd_Ref( out_pair.second );
    }
    else
    {
      out_pair.second = bdd_zero; Cudd_Ref( bdd_zero );
    }
  }

  for ( auto& kv : wires )
    if ( kv.second ) Cudd_RecursiveDeref( bdd.cudd, kv.second );

  Cudd_RecursiveDeref( bdd.cudd, bdd_one );
  Cudd_RecursiveDeref( bdd.cudd, bdd_zero );

  return true;
}

} // namespace cirkit
