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

#ifndef CLI_BDD_SERVER_COMMAND_HPP
#define CLI_BDD_SERVER_COMMAND_HPP

#include <cli/cirkit_command.hpp>
#include <cudd.h>
#include <memory>
#include <string>
#include <vector>

#include <core/io/read_pla_to_bdd.hpp>

namespace cirkit
{

class bdd_server_command : public cirkit_command
{
public:
  bdd_server_command( const environment::ptr& env );

protected:
  void execute() override;

private:
  std::unique_ptr<BDDTable> bdd_table_;
  DdManager* mgr_;
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
  std::vector<int> current_ordering_;
  std::string loaded_filepath_;

  std::string handle_load( const std::string& args );
  std::string handle_swap( const std::string& args );
  std::string handle_query();
  std::string handle_query_proxy();
  std::string handle_query_structure();
  std::string handle_shuffle( const std::string& args );
  std::string handle_score_adj_swaps();
  std::string handle_best_adj_swap();
  std::string handle_score_adj_swaps_proxy();
  std::string handle_best_adj_swap_proxy();
  std::string handle_gc();
  std::string handle_debug_check();

  int compute_shared_nodes();
  int compute_shared_nodes( const BDDTable& table ) const;
  long long compute_proxy_score() const;
  long long compute_pair_proxy_weight( int var_a, int var_b ) const;
  long long estimate_adjacent_swap_proxy_score( int level ) const;
  int evaluate_order_exact( const std::vector<int>& ordering ) const;
  void cleanup();
};

}

#endif
