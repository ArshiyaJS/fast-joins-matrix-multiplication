#include "fj/memory.hpp"

#include <windows.h>
#include <psapi.h>

#pragma comment(lib, "psapi.lib")

namespace fj {

std::uint64_t peak_rss_bytes() {
    PROCESS_MEMORY_COUNTERS counters;
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        return 0;
    }
    return static_cast<std::uint64_t>(counters.PeakWorkingSetSize);
}

} // namespace fj
