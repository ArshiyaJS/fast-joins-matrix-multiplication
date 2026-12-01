// ==========================================================================
// Debug Algorithms (test fixtures for cpp/core, NOT baselines)
// ==========================================================================
// cpp/core contains no real join algorithm. These two brute-force joins exist
// only so the core tests can exercise the registry, the pybind11 boundary and
// all three output modes before any algorithm branch exists. They are
// O(product of input sizes) and refuse inputs above a small limit.

#include <algorithm>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "fj/checked_math.hpp"
#include "fj/output.hpp"
#include "fj/registry.hpp"
#include "fj/timer.hpp"

namespace fj {
namespace {

constexpr std::uint64_t DEBUG_MAX_COMBINATIONS = 50'000'000;

// ==========================================================================
// 1. Nested-Loop Binary Join
// ==========================================================================
JoinResult debug_nested_loop(const JoinInput& input, Diagnostics& diagnostics) {
    const Relation& left = input.relations[0];
    const Relation& right = input.relations[1];

    std::uint64_t combinations = checked_mul(static_cast<std::uint64_t>(left.num_rows),
                                             static_cast<std::uint64_t>(right.num_rows));
    if (combinations > DEBUG_MAX_COMBINATIONS) {
        throw InvalidArgument("_debug_nested_loop is for tiny inputs only");
    }

    std::vector<const std::int64_t*> left_keys;
    std::vector<const std::int64_t*> right_keys;
    for (std::size_t k = 0; k < input.left_keys.size(); ++k) {
        left_keys.push_back(left.column(input.left_keys[k]));
        right_keys.push_back(right.column(input.right_keys[k]));
    }

    PairSink sink(input.mode, input.output_budget);
    PhaseTimer timer(diagnostics);

    // --- Probe Phase (every pair) ---
    timer.start("probe");
    std::int64_t comparisons = 0;
    for (std::int64_t i = 0; i < left.num_rows; ++i) {
        for (std::int64_t j = 0; j < right.num_rows; ++j) {
            ++comparisons;
            bool match = true;
            for (std::size_t k = 0; k < left_keys.size(); ++k) {
                if (left_keys[k][i] != right_keys[k][j]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                sink.emit(i, j);
            }
        }
    }
    timer.stop("probe");

    diagnostics.set_counter("comparisons", comparisons);
    return sink.finish();
}

// ==========================================================================
// 2. Brute-Force Multi-Way Join
// ==========================================================================
JoinResult debug_nested_loop_multiway(const JoinInput& input, Diagnostics& diagnostics) {
    const auto& relations = input.relations;

    // --- Plan Phase: variable order = given order, else first appearance ---
    std::vector<std::string> variables = input.variable_order;
    if (variables.empty()) {
        for (const auto& rel : relations) {
            for (const auto& col : rel.column_names) {
                if (std::find(variables.begin(), variables.end(), col) == variables.end()) {
                    variables.push_back(col);
                }
            }
        }
    }
    std::map<std::string, int> var_index;
    for (int v = 0; v < static_cast<int>(variables.size()); ++v) {
        var_index[variables[v]] = v;
    }
    for (const auto& rel : relations) {
        for (const auto& col : rel.column_names) {
            if (!var_index.count(col)) {
                throw InvalidArgument("variable '" + col + "' is missing from variable_order");
            }
        }
    }

    std::uint64_t combinations = 1;
    for (const auto& rel : relations) {
        combinations = checked_mul(combinations, static_cast<std::uint64_t>(rel.num_rows));
    }
    if (combinations > DEBUG_MAX_COMBINATIONS) {
        throw InvalidArgument("_debug_nested_loop_multiway is for tiny inputs only");
    }

    // --- Search Phase: odometer over one row per relation ---
    PhaseTimer timer(diagnostics);
    timer.start("search");
    std::map<std::vector<std::int64_t>, std::uint64_t> bag;
    if (combinations > 0) {
        std::vector<std::int64_t> rows(relations.size(), 0);
        std::vector<std::int64_t> binding(variables.size());
        std::vector<char> bound(variables.size());
        while (true) {
            std::fill(bound.begin(), bound.end(), static_cast<char>(0));
            bool consistent = true;
            for (std::size_t r = 0; r < relations.size() && consistent; ++r) {
                const Relation& rel = relations[r];
                for (int c = 0; c < rel.num_columns(); ++c) {
                    int v = var_index[rel.column_names[c]];
                    std::int64_t value = rel.columns[c][rows[r]];
                    if (!bound[v]) {
                        bound[v] = 1;
                        binding[v] = value;
                    } else if (binding[v] != value) {
                        consistent = false;
                        break;
                    }
                }
            }
            if (consistent) {
                bag[binding] += 1;
            }

            // --- Advance the odometer ---
            std::size_t r = 0;
            while (r < relations.size()) {
                if (++rows[r] < relations[r].num_rows) {
                    break;
                }
                rows[r] = 0;
                ++r;
            }
            if (r == relations.size()) {
                break;
            }
        }
    }
    timer.stop("search");

    // --- Output Phase ---
    timer.start("materialise");
    BindingSink sink(input.mode, input.output_budget, variables);
    for (const auto& entry : bag) {
        sink.emit(entry.first.data(), entry.second);
    }
    timer.stop("materialise");

    diagnostics.set_counter("combinations", static_cast<std::int64_t>(combinations));
    diagnostics.set_counter("distinct_bindings", static_cast<std::int64_t>(bag.size()));
    return sink.finish();
}

// ==========================================================================
// 3. Registration
// ==========================================================================
const AlgorithmRegistrar register_debug_nested_loop({
    "_debug_nested_loop",
    AlgorithmKind::binary,
    "Test fixture: brute-force nested-loop binary join",
    {OutputMode::count, OutputMode::materialise},
    {},
    &debug_nested_loop,
});

const AlgorithmRegistrar register_debug_nested_loop_multiway({
    "_debug_nested_loop_multiway",
    AlgorithmKind::multiway,
    "Test fixture: brute-force multi-way join over every row combination",
    {OutputMode::count, OutputMode::materialise, OutputMode::factorised},
    {},
    &debug_nested_loop_multiway,
});

} // namespace
} // namespace fj
