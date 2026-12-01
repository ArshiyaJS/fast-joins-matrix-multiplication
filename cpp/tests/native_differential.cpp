// ==========================================================================
// Native Differential Tester (runs without Python, so ASan works on Windows)
// ==========================================================================
// For every registered algorithm, random small inputs are joined and compared
// with the brute-force debug joins from cpp/core:
//   binary   -> _debug_nested_loop            (count + sorted row-id pairs)
//   multiway -> _debug_nested_loop_multiway   (count + sorted bindings / multiplicities)
// Built by the debug preset with AddressSanitizer:
//     cmake --preset win-clangcl-debug && cmake --build --preset win-clangcl-debug
//     out\build\win-clangcl-debug\fj_native_differential.exe [iterations]

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "fj/registry.hpp"

namespace {

using Column = std::vector<std::int64_t>;

constexpr std::int64_t I64_MIN = std::numeric_limits<std::int64_t>::min();
constexpr std::int64_t I64_MAX = std::numeric_limits<std::int64_t>::max();

// ==========================================================================
// 1. Random Inputs
// ==========================================================================
struct OwnedRelation {
    std::string name;
    std::vector<std::string> column_names;
    std::vector<Column> columns;

    fj::Relation view() const {
        fj::Relation rel;
        rel.name = name;
        rel.column_names = column_names;
        for (const auto& c : columns) {
            rel.columns.push_back(c.data());
        }
        rel.num_rows = columns.empty() ? 0 : static_cast<std::int64_t>(columns[0].size());
        return rel;
    }
};

// Keys come from a small domain, then are spread with a random offset/stride so
// INT64 extremes, negative keys and power-of-two strides all appear.
std::int64_t random_key(std::mt19937_64& rng, int domain, int style) {
    std::int64_t k = static_cast<std::int64_t>(rng() % static_cast<std::uint64_t>(domain));
    switch (style) {
        case 0: return k;
        case 1: return -k - 1;
        case 2: return k * (std::int64_t{1} << 20);
        case 3: return k == 0 ? I64_MIN : (k == 1 ? I64_MAX : k - 2);
        default: return I64_MAX - k;
    }
}

OwnedRelation random_relation(std::mt19937_64& rng, const std::string& name,
                              const std::vector<std::string>& cols, int max_rows, int domain, int style) {
    OwnedRelation rel;
    rel.name = name;
    rel.column_names = cols;
    int rows = static_cast<int>(rng() % static_cast<std::uint64_t>(max_rows + 1));
    for (std::size_t c = 0; c < cols.size(); ++c) {
        Column col(rows);
        for (int r = 0; r < rows; ++r) {
            col[r] = random_key(rng, domain, style);
        }
        rel.columns.push_back(std::move(col));
    }
    return rel;
}

// ==========================================================================
// 2. Canonical Results
// ==========================================================================
std::vector<std::pair<std::int64_t, std::int64_t>> sorted_pairs(const fj::JoinResult& r) {
    std::vector<std::pair<std::int64_t, std::int64_t>> pairs;
    if (r.columns.size() == 2) {
        for (std::size_t i = 0; i < r.columns[0].size(); ++i) {
            pairs.emplace_back(r.columns[0][i], r.columns[1][i]);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

// Bag of bindings in the given variable order, expanded with multiplicities.
std::vector<std::pair<std::vector<std::int64_t>, std::uint64_t>> sorted_bag(const fj::JoinResult& r,
                                                                             const std::vector<std::string>& order) {
    std::vector<std::pair<std::vector<std::int64_t>, std::uint64_t>> rows;
    std::size_t n = r.columns.empty() ? 0 : r.columns[0].size();
    for (std::size_t i = 0; i < n; ++i) {
        std::vector<std::int64_t> binding;
        for (const auto& v : order) {
            auto it = std::find(r.column_names.begin(), r.column_names.end(), v);
            binding.push_back(r.columns[static_cast<std::size_t>(it - r.column_names.begin())][i]);
        }
        rows.emplace_back(binding, r.multiplicity.empty() ? 1 : r.multiplicity[i]);
    }
    std::sort(rows.begin(), rows.end());
    // --- merge equal bindings so factorised and materialised compare equal ---
    std::vector<std::pair<std::vector<std::int64_t>, std::uint64_t>> merged;
    for (auto& row : rows) {
        if (!merged.empty() && merged.back().first == row.first) {
            merged.back().second += row.second;
        } else {
            merged.push_back(row);
        }
    }
    return merged;
}

fj::JoinResult run(const std::string& algo, fj::JoinInput input, fj::OutputMode mode) {
    input.mode = mode;
    input.output_budget = 10'000'000;
    fj::Diagnostics diag;
    return fj::run_algorithm(algo, input, diag);
}

bool supports(const fj::AlgorithmInfo& info, fj::OutputMode mode) {
    return std::find(info.modes.begin(), info.modes.end(), mode) != info.modes.end();
}

// ==========================================================================
// 3. Differential Checks
// ==========================================================================
int check_binary(const fj::AlgorithmInfo& info, std::mt19937_64& rng, int iterations) {
    int failures = 0;
    for (int it = 0; it < iterations; ++it) {
        int style = static_cast<int>(rng() % 5);
        int domain = 1 + static_cast<int>(rng() % 12);
        bool composite = (rng() % 4) == 0;
        std::vector<std::string> cols = composite ? std::vector<std::string>{"k0", "k1"} : std::vector<std::string>{"k0"};
        OwnedRelation left = random_relation(rng, "left", cols, 60, domain, style);
        OwnedRelation right = random_relation(rng, "right", cols, 60, domain, style);

        fj::JoinInput input;
        input.relations = {left.view(), right.view()};
        input.left_keys = cols;
        input.right_keys = cols;

        fj::JoinResult ref = run("_debug_nested_loop", input, fj::OutputMode::materialise);
        if (supports(info, fj::OutputMode::materialise)) {
            fj::JoinResult got = run(info.name, input, fj::OutputMode::materialise);
            if (sorted_pairs(got) != sorted_pairs(ref) || got.count != ref.count) {
                std::cerr << "  FAIL " << info.name << " materialise iteration " << it << ": " << got.count
                          << " vs " << ref.count << "\n";
                ++failures;
            }
        }
        if (supports(info, fj::OutputMode::count)) {
            fj::JoinResult got = run(info.name, input, fj::OutputMode::count);
            if (got.count != ref.count) {
                std::cerr << "  FAIL " << info.name << " count iteration " << it << "\n";
                ++failures;
            }
        }
    }
    return failures;
}

int check_multiway(const fj::AlgorithmInfo& info, std::mt19937_64& rng, int iterations) {
    const std::vector<std::vector<std::vector<std::string>>> shapes = {
        {{"A", "B"}, {"B", "C"}},
        {{"A", "B"}, {"B", "C"}, {"C", "A"}},
        {{"A", "B"}, {"B", "C"}, {"C", "D"}, {"D", "A"}},
        {{"B", "A"}, {"B", "C"}, {"B", "D"}},
        {{"A", "B", "C"}, {"C", "D"}},
    };
    int failures = 0;
    for (int it = 0; it < iterations; ++it) {
        const auto& shape = shapes[rng() % shapes.size()];
        int style = static_cast<int>(rng() % 5);
        int domain = 1 + static_cast<int>(rng() % 4);
        std::vector<OwnedRelation> owned;
        for (std::size_t r = 0; r < shape.size(); ++r) {
            owned.push_back(random_relation(rng, "R" + std::to_string(r), shape[r], 10, domain, style));
        }

        std::vector<std::string> order;
        for (const auto& cols : shape) {
            for (const auto& c : cols) {
                if (std::find(order.begin(), order.end(), c) == order.end()) {
                    order.push_back(c);
                }
            }
        }
        std::shuffle(order.begin(), order.end(), rng);

        fj::JoinInput input;
        for (const auto& rel : owned) {
            input.relations.push_back(rel.view());
        }
        input.variable_order = order;

        auto ref = sorted_bag(run("_debug_nested_loop_multiway", input, fj::OutputMode::factorised), order);
        for (fj::OutputMode mode : {fj::OutputMode::materialise, fj::OutputMode::factorised}) {
            if (!supports(info, mode)) {
                continue;
            }
            auto got = sorted_bag(run(info.name, input, mode), order);
            if (got != ref) {
                std::cerr << "  FAIL " << info.name << " " << fj::output_mode_name(mode) << " iteration " << it << "\n";
                ++failures;
            }
        }
    }
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    int iterations = argc > 1 ? std::atoi(argv[1]) : 500;
    std::mt19937_64 rng(20261201);
    int failures = 0;

    std::cout << "Native differential test, " << iterations << " random cases per algorithm\n";
    for (const fj::AlgorithmInfo* info : fj::list_algorithms()) {
        int f = 0;
        try {
            f = info->kind == fj::AlgorithmKind::binary ? check_binary(*info, rng, iterations)
                                                        : check_multiway(*info, rng, iterations);
        } catch (const std::exception& e) {
            std::cerr << "  ERROR " << info->name << ": " << e.what() << "\n";
            f = 1;
        }
        std::cout << (f == 0 ? "  PASS " : "  FAIL ") << info->name << "\n";
        failures += f;
    }
    std::cout << (failures == 0 ? "ALL PASSED\n" : "FAILURES: " + std::to_string(failures) + "\n");
    return failures == 0 ? 0 : 1;
}
