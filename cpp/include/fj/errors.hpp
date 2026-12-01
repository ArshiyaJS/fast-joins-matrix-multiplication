#pragma once

#include <stdexcept>
#include <string>

namespace fj {

// ==========================================================================
// Exceptions (each one becomes a Python exception in bindings.cpp)
// ==========================================================================

// Bad arguments: wrong lengths, unknown parameters, unsupported modes.
// Python sees ValueError.
class InvalidArgument : public std::invalid_argument {
public:
    explicit InvalidArgument(const std::string& msg) : std::invalid_argument(msg) {}
};

// A uint64 output count or multiplicity product overflowed.
// Python sees OverflowError.
class CountOverflow : public std::overflow_error {
public:
    explicit CountOverflow(const std::string& msg) : std::overflow_error(msg) {}
};

// materialise mode would produce more rows than the output budget allows.
// Python sees fastjoins.OutputTooLarge.
class OutputTooLarge : public std::runtime_error {
public:
    explicit OutputTooLarge(const std::string& msg) : std::runtime_error(msg) {}
};

} // namespace fj
