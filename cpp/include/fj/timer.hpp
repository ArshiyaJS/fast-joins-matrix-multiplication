#pragma once

#include <chrono>
#include <map>
#include <string>
#include <utility>

#include "fj/result.hpp"

namespace fj {

// ==========================================================================
// PhaseTimer
// ==========================================================================
// The C++ twin of the Python pattern:
//     t_build_start = time.perf_counter()
//     ...
//     diagnostics['build_time_sec'] = time.perf_counter() - t_build_start
//
// steady_clock is monotonic. On Windows it uses QueryPerformanceCounter.
// Calling start/stop on the same phase twice adds the two intervals.

class PhaseTimer {
public:
    using Clock = std::chrono::steady_clock;

    explicit PhaseTimer(Diagnostics& diagnostics) : diagnostics_(diagnostics) {}

    void start(const std::string& phase) { started_[phase] = Clock::now(); }

    void stop(const std::string& phase) {
        auto it = started_.find(phase);
        if (it == started_.end()) {
            return;
        }
        std::chrono::duration<double> elapsed = Clock::now() - it->second;
        diagnostics_.phase_seconds[phase] += elapsed.count();
        started_.erase(it);
    }

private:
    Diagnostics& diagnostics_;
    std::map<std::string, Clock::time_point> started_;
};

// --- RAII version: times a whole scope ---
class ScopedPhase {
public:
    ScopedPhase(PhaseTimer& timer, std::string phase) : timer_(timer), phase_(std::move(phase)) {
        timer_.start(phase_);
    }
    ~ScopedPhase() { timer_.stop(phase_); }

    ScopedPhase(const ScopedPhase&) = delete;
    ScopedPhase& operator=(const ScopedPhase&) = delete;

private:
    PhaseTimer& timer_;
    std::string phase_;
};

} // namespace fj
