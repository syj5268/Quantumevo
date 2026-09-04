/* cudd_blif_init_ordering.cpp
 *
 * Seeded weighted‑connectivity heuristic.
 *   1. Parse .inputs list.
 *   2. For each .names gate, count co‑occurrences of its fanin literals.
 *   3. Score each input by the sum of its co‑occurrence weights.
 *   4. Sort inputs descending by score; ties are broken by a
 *      deterministic shuffle seeded with the supplied `seed`.
 *
 * Returns a permutation of input indices (0‑based) or an empty vector on
 * parse failure.
 */

#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <unordered_map>
#include <random>
#include <algorithm>

namespace cirkit
{

std::vector<unsigned> init_order_from_blif(
    const std::string& filename,
    unsigned           seed )
{
    std::ifstream in( filename );
    if ( !in.is_open() )
        return {};

    // -----------------------------------------------------------------
    // 1. Read .inputs (may span several lines, continuation with '\')
    // -----------------------------------------------------------------
    std::vector<std::string> inputs;
    std::string line;
    bool in_inputs = false;
    while ( std::getline( in, line ) )
    {
        // strip comments
        auto comment_pos = line.find( '#' );
        if ( comment_pos != std::string::npos )
            line.erase( comment_pos );

        std::istringstream ss( line );
        std::string token;
        if ( !( ss >> token ) )
        {
            // empty line – end of a continued .inputs list
            if ( in_inputs && line.back() != '\\' )
                in_inputs = false;
            continue;
        }

        if ( token == ".inputs" )
        {
            in_inputs = true;
            // fall‑through: read the rest of the line as input names
        }

        if ( in_inputs )
        {
            // token already holds either ".inputs" or the first name
            if ( token != ".inputs" )
                if ( token != "\\" )
                    inputs.push_back( token );

            // read remaining tokens of this line
            while ( ss >> token )
                if ( token != "\\" )
                    inputs.push_back( token );

            // continuation?
            if ( line.back() == '\\' )
                in_inputs = true;
            else
                in_inputs = false;
        }

        if ( token == ".end" )
            break;
    }

    if ( inputs.empty() )
        return {};

    // map variable name → index in inputs vector
    std::unordered_map<std::string, unsigned> name_to_idx;
    for ( unsigned i = 0; i < inputs.size(); ++i )
        name_to_idx[ inputs[i] ] = i;

    // -----------------------------------------------------------------
    // 2. Parse .names gates and accumulate co‑occurrence counts
    // -----------------------------------------------------------------
    const unsigned n = inputs.size();
    std::vector<std::vector<unsigned>> adj( n, std::vector<unsigned>( n, 0 ) );

    // rewind to beginning to parse gates
    in.clear();
    in.seekg( 0 );
    while ( std::getline( in, line ) )
    {
        // strip comments
        auto comment_pos = line.find( '#' );
        if ( comment_pos != std::string::npos )
            line.erase( comment_pos );

        std::istringstream ss( line );
        std::string token;
        if ( !( ss >> token ) )
            continue;

        if ( token != ".names" )
            continue;

        // collect all literals on this line (may be continued)
        std::vector<std::string> literals;
        while ( ss >> token )
            if ( token != "\\" )
                literals.push_back( token );

        // handle continuation lines (simple approach: ignore for now)
        // For our heuristic we only need the fanin literals, i.e. all
        // but the last token (the output variable).
        if ( literals.size() < 2 )
            continue; // not a proper gate

        literals.pop_back(); // discard output literal

        // translate literals to input indices
        std::vector<unsigned> fanins;
        for ( const auto& lit : literals )
        {
            auto it = name_to_idx.find( lit );
            if ( it != name_to_idx.end() )
                fanins.push_back( it->second );
        }

        // update adjacency matrix
        for ( size_t i = 0; i < fanins.size(); ++i )
            for ( size_t j = i + 1; j < fanins.size(); ++j )
            {
                unsigned a = fanins[i];
                unsigned b = fanins[j];
                ++adj[a][b];
                ++adj[b][a];
            }
    }

    // -----------------------------------------------------------------
    // 3. Compute scores (sum of adjacency weights)
    // -----------------------------------------------------------------
    std::vector<unsigned> score( n, 0 );
    for ( unsigned i = 0; i < n; ++i )
        for ( unsigned j = 0; j < n; ++j )
            score[i] += adj[i][j];

    // -----------------------------------------------------------------
    // 4. Sort by score, break ties with seeded randomness
    // -----------------------------------------------------------------
    std::vector<unsigned> order( n );
    for ( unsigned i = 0; i < n; ++i )
        order[i] = i;

    // generate a deterministic random key per index
    std::mt19937 rng( seed );
    std::vector<uint64_t> rand_key( n );
    for ( unsigned i = 0; i < n; ++i )
        rand_key[i] = rng();

    std::stable_sort( order.begin(), order.end(),
        [&]( unsigned a, unsigned b )
        {
            if ( score[a] != score[b] )
                return score[a] > score[b];           // higher score first
            return rand_key[a] < rand_key[b];         // tie‑breaker
        } );

    return order;
}

} // namespace cirkit
