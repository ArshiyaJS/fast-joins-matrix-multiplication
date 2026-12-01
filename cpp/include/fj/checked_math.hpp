#pragma once

#include <cstdint>
#include <limits>
#include <string>

#include "fj/errors.hpp"

namespace fj {

// ==========================================================================
// Overflow-Checked uint64 Arithmetic for Output Counts
// ==========================================================================
// Output sizes are counted in uint64. A hot key with 70k x 70k matches already
// passes 2^32, so every count goes through these helpers and throws
// CountOverflow instead of silently wrapping around.

inline std::uint64_t checked_add(std::uint64_t a, std::uint64_t b) {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        throw CountOverflow("uint64 overflow in count: " + std::to_string(a) + " + " + std::to_string(b));
    }
    return a + b;
}

inline std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b) {
    if (a != 0 && b > std::numeric_limits<std::uint64_t>::max() / a) {
        throw CountOverflow("uint64 overflow in count: " + std::to_string(a) + " * " + std::to_string(b));
    }
    return a * b;
}

} // namespace fj
