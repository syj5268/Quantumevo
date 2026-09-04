/* CirKit: A circuit toolkit
 * Read BLIF directly into a BDD (via direct parsing)
 */

#ifndef READ_BLIF_TO_BDD_HPP
#define READ_BLIF_TO_BDD_HPP

#include <string>
#include <core/properties.hpp>
#include <core/io/read_pla_to_bdd.hpp>

namespace cirkit
{
  /**
   * @brief Reads a BDD from a BLIF file
   *
   * Direct Yosys-compatible BLIF parser that builds CUDD BDDs.
   */
  bool read_blif_to_bdd( BDDTable& bdd, const std::string& filename,
                         const properties::ptr& settings = properties::ptr(),
                         const properties::ptr& statistics = properties::ptr() );

}

#endif /* READ_BLIF_TO_BDD_HPP */
