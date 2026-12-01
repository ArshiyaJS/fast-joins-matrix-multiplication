#pragma once

#include <cstdint>

namespace fj {

// ==========================================================================
// Peak Resident Memory
// ==========================================================================
// Windows: GetProcessMemoryInfo -> PeakWorkingSetSize  (platform/memory_windows.cpp)
// Linux:   getrusage -> ru_maxrss                       (platform/memory_linux.cpp)
// Returns 0 if the OS call fails.

std::uint64_t peak_rss_bytes();

} // namespace fj
