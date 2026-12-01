#pragma once

namespace fj {

// ==========================================================================
// Thread Pinning
// ==========================================================================
// Windows: SetThreadAffinityMask         (platform/affinity_windows.cpp)
// Linux:   pthread_setaffinity_np        (platform/affinity_linux.cpp)
// With OpenMP, prefer OMP_PLACES=cores and OMP_PROC_BIND=close instead.

// Pins the calling thread to one logical core. Returns false on failure.
bool pin_current_thread(int core);

// Number of logical cores visible to this process.
int logical_core_count();

} // namespace fj
