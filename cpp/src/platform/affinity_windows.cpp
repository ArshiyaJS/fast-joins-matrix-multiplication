#include "fj/affinity.hpp"

#include <windows.h>

namespace fj {

// Machines with more than 64 logical cores need SetThreadGroupAffinity;
// this covers group 0, which is all of the laptop's 22 logical cores.
bool pin_current_thread(int core) {
    if (core < 0 || core >= 64) {
        return false;
    }
    DWORD_PTR mask = static_cast<DWORD_PTR>(1) << core;
    return SetThreadAffinityMask(GetCurrentThread(), mask) != 0;
}

int logical_core_count() {
    return static_cast<int>(GetActiveProcessorCount(ALL_PROCESSOR_GROUPS));
}

} // namespace fj
