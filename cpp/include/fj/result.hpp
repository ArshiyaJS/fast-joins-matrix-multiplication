#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "fj/errors.hpp"

namespace fj {

// ==========================================================================
// 1. Output Modes (the fairness contract)
// ==========================================================================
// Every algorithm in one comparison runs in the same mode.
//
//   mode         binary joins                    multi-way (LFTJ)
//   count        uint64 bag size                 uint64 bag size
//   materialise  left row ids, right row ids     one int64 column per variable (bag expanded)
//   factorised   not supported                   unique bindings + multiplicity
//   project      reserved for the MM phase       reserved for the MM phase

enum class OutputMode { count, materialise, factorised, project };

inline OutputMode parse_output_mode(const std::string& mode) {
    if (mode == "count") return OutputMode::count;
    if (mode == "materialise" || mode == "materialize") return OutputMode::materialise;
    if (mode == "factorised" || mode == "factorized") return OutputMode::factorised;
    if (mode == "project") return OutputMode::project;
    throw InvalidArgument("unknown output mode '" + mode + "' (expected count, materialise, factorised or project)");
}

inline std::string output_mode_name(OutputMode mode) {
    switch (mode) {
        case OutputMode::count: return "count";
        case OutputMode::materialise: return "materialise";
        case OutputMode::factorised: return "factorised";
        case OutputMode::project: return "project";
    }
    return "unknown";
}

// ==========================================================================
// 2. Diagnostics
// ==========================================================================
// Mirrors the Python diagnostics dict. Python flattens it to keys like
// 'build_time_sec', 'probes', 'peak_rss_bytes'.

struct Diagnostics {
    std::map<std::string, double> phase_seconds;
    std::map<std::string, std::int64_t> counters;
    std::map<std::string, std::string> info;
    std::uint64_t peak_rss_bytes = 0;

    void add_counter(const std::string& name, std::int64_t value) { counters[name] += value; }
    void set_counter(const std::string& name, std::int64_t value) { counters[name] = value; }
    void max_counter(const std::string& name, std::int64_t value) {
        auto it = counters.find(name);
        if (it == counters.end() || value > it->second) {
            counters[name] = value;
        }
    }
};

// ==========================================================================
// 3. JoinResult
// ==========================================================================
// count        -> count only
// materialise  -> columns (binary: {left_row, right_row}; LFTJ: one per variable)
// factorised   -> columns (unique bindings) + multiplicity

struct JoinResult {
    OutputMode mode = OutputMode::count;
    std::uint64_t count = 0;
    std::vector<std::string> column_names;
    std::vector<std::vector<std::int64_t>> columns;
    std::vector<std::uint64_t> multiplicity;
};

} // namespace fj
