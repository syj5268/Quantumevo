/* cudd_blif_init_ordering.hpp
 *
 * Interface for the LLM-evolvable stage-1 BDD variable ordering function.
 * Implementation lives in cudd_blif_init_ordering.cpp (the only file LLM
 * modifies for stage-1; recompiles in ~0.3 s without touching
 * read_blif_to_bdd.cpp).
 */
#pragma once

#include <string>
#include <vector>

namespace cirkit
{

/**
 * Compute an initial variable ordering for a BLIF circuit.
 *
 * Parses the BLIF file, extracts structural features (fan-out,
 * gate-downstream depth, reconvergence, cooperative co-occurrence), and
 * returns a permutation of {0, 1, …, n-1} (indices into the .inputs list).
 *
 * @param filename  Path to the BLIF file.
 * @param seed      Random seed for any stochastic steps.
 * @return          Variable ordering as 0-based indices, or empty vector on
 *                  parse failure (caller falls back to natural order).
 */
std::vector<unsigned> init_order_from_blif(
    const std::string& filename,
    unsigned           seed );

} // namespace cirkit
