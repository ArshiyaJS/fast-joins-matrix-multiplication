// ==========================================================================
// Leapfrog Triejoin, multi-way WCOJ (C++ port of ZeroCopyLFTJEngine)
// ==========================================================================
// Python version (leapfrog_improved.py): pick a connected variable order, lexsort
// each relation in that order, then bind one variable at a time by intersecting
// the sorted columns with searchsorted, keeping only [lo, hi) ranges per
// relation ("zero-copy": no per-level index arrays). Bag semantics: duplicates
// multiply. Output is factorised (binding, multiplicity).
//
// C++ version, same design:
//   - Plan Phase: the same connected order heuristic (fewest distinct values
//     first, then the smallest variable that shares a relation with the bound
//     ones; ties by name), unless an order is given.
//   - Sort Phase: each relation's rows are sorted lexicographically on its
//     attributes in the global order, into COPIES of the columns (inputs are
//     never modified; a table used twice gets two independent sorted copies).
//   - Search Phase: recursion over variables. At each level, the relations
//     that contain the variable are intersected by leapfrog: seek every cursor
//     to the current maximum with lower_bound until all agree, bind the value,
//     narrow each range to that value, recurse, then move past it.
//   - Terminal: when every variable is bound, the multiplicity is the product
//     of all remaining range sizes (duplicate rows). use_hash_terminal = 1
//     handles the LAST variable in bulk, as the Python hash terminal does: walk
//     the distinct values of the smallest range and count each in the others.
//   - Output goes through BindingSink: count / materialise / factorised.
//     Multiplicity products are overflow-checked.
//
// Recursion depth = number of variables (bounded at 256).

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "fj/checked_math.hpp"
#include "fj/output.hpp"
#include "fj/registry.hpp"
#include "fj/timer.hpp"

namespace fj {
namespace {

constexpr int MAX_VARIABLES = 256;

// ==========================================================================
// 1. Plan Phase: connected variable order
// ==========================================================================
std::vector<std::string> connected_variable_order(const std::vector<Relation>& relations) {
    std::map<std::string, std::vector<std::int64_t>> values;
    for (const auto& rel : relations) {
        for (int c = 0; c < rel.num_columns(); ++c) {
            auto& v = values[rel.column_names[c]];
            v.insert(v.end(), rel.columns[c], rel.columns[c] + rel.num_rows);
        }
    }
    std::map<std::string, std::int64_t> domain;
    for (auto& entry : values) {
        auto& v = entry.second;
        std::sort(v.begin(), v.end());
        domain[entry.first] = static_cast<std::int64_t>(std::unique(v.begin(), v.end()) - v.begin());
    }

    auto smaller = [&](const std::string& a, const std::string& b) {
        return domain[a] != domain[b] ? domain[a] < domain[b] : a < b;
    };

    std::vector<std::string> order;
    std::set<std::string> bound;
    while (bound.size() < domain.size()) {
        std::string best;
        bool found = false;
        // --- Prefer variables that share a relation with a bound one ---
        for (const auto& entry : domain) {
            const std::string& v = entry.first;
            if (bound.count(v)) continue;
            bool connected = false;
            for (const auto& rel : relations) {
                bool has_v = std::find(rel.column_names.begin(), rel.column_names.end(), v) != rel.column_names.end();
                if (!has_v) continue;
                for (const auto& c : rel.column_names) {
                    if (bound.count(c)) connected = true;
                }
            }
            if (connected && (!found || smaller(v, best))) {
                best = v;
                found = true;
            }
        }
        // --- None connected (start, or a disconnected component): smallest overall ---
        if (!found) {
            for (const auto& entry : domain) {
                if (!bound.count(entry.first) && (!found || smaller(entry.first, best))) {
                    best = entry.first;
                    found = true;
                }
            }
        }
        bound.insert(best);
        order.push_back(best);
    }
    return order;
}

// ==========================================================================
// 2. Sorted Relation (trie as sorted columns + ranges)
// ==========================================================================
struct SortedRelation {
    std::int64_t rows = 0;
    std::vector<int> var_of_level;                      // global variable index of each sorted column
    std::vector<std::vector<std::int64_t>> columns;     // sorted copies, in variable order
};

SortedRelation sort_relation(const Relation& rel, const std::map<std::string, int>& var_index) {
    SortedRelation out;
    out.rows = rel.num_rows;

    // --- Attribute order = global variable order ---
    std::vector<int> col_order(static_cast<std::size_t>(rel.num_columns()));
    for (int c = 0; c < rel.num_columns(); ++c) col_order[static_cast<std::size_t>(c)] = c;
    std::sort(col_order.begin(), col_order.end(), [&](int a, int b) {
        return var_index.at(rel.column_names[a]) < var_index.at(rel.column_names[b]);
    });

    // --- Lexicographic sort of a row permutation ---
    std::vector<std::int64_t> perm(static_cast<std::size_t>(rel.num_rows));
    for (std::int64_t i = 0; i < rel.num_rows; ++i) perm[static_cast<std::size_t>(i)] = i;
    std::sort(perm.begin(), perm.end(), [&](std::int64_t a, std::int64_t b) {
        for (int c : col_order) {
            std::int64_t x = rel.columns[c][a];
            std::int64_t y = rel.columns[c][b];
            if (x != y) return x < y;
        }
        return false;
    });

    for (int c : col_order) {
        out.var_of_level.push_back(var_index.at(rel.column_names[c]));
        std::vector<std::int64_t> col(static_cast<std::size_t>(rel.num_rows));
        for (std::int64_t i = 0; i < rel.num_rows; ++i) {
            col[static_cast<std::size_t>(i)] = rel.columns[c][perm[static_cast<std::size_t>(i)]];
        }
        out.columns.push_back(std::move(col));
    }
    return out;
}

// ==========================================================================
// 3. Search Phase (leapfrog over the variable order)
// ==========================================================================
class LeapfrogSearch {
public:
    LeapfrogSearch(const std::vector<SortedRelation>& rels, int num_vars, bool hash_terminal, BindingSink& sink)
        : rels_(rels), num_vars_(num_vars), hash_terminal_(hash_terminal), sink_(sink),
          lo_(rels.size(), 0), hi_(rels.size(), 0), binding_(static_cast<std::size_t>(num_vars), 0),
          active_(static_cast<std::size_t>(num_vars)) {
        for (std::size_t r = 0; r < rels.size(); ++r) {
            hi_[r] = rels[r].rows;
            for (std::size_t level = 0; level < rels[r].var_of_level.size(); ++level) {
                active_[static_cast<std::size_t>(rels[r].var_of_level[level])].push_back(
                    {static_cast<int>(r), rels[r].columns[level].data()});
            }
        }
    }

    void run() { search(0); }

    std::int64_t steps = 0;
    std::int64_t terminal_calls = 0;

private:
    struct Active {
        int rel;
        const std::int64_t* col;
    };

    // --- Every variable bound: multiplicity = product of all range sizes ---
    std::uint64_t remaining_product(const std::vector<char>* skip) const {
        std::uint64_t mult = 1;
        for (std::size_t r = 0; r < rels_.size(); ++r) {
            if (skip && (*skip)[r]) continue;
            mult = checked_mul(mult, static_cast<std::uint64_t>(hi_[r] - lo_[r]));
        }
        return mult;
    }

    void search(int var) {
        if (var == num_vars_) {
            sink_.emit(binding_.data(), remaining_product(nullptr));
            return;
        }
        const std::vector<Active>& act = active_[static_cast<std::size_t>(var)];
        if (hash_terminal_ && var == num_vars_ - 1) {
            terminal(var, act);
            return;
        }

        const std::size_t k = act.size();
        std::vector<std::int64_t> pos(k);
        std::vector<std::int64_t> end(k);
        for (std::size_t i = 0; i < k; ++i) {
            pos[i] = lo_[static_cast<std::size_t>(act[i].rel)];
            end[i] = hi_[static_cast<std::size_t>(act[i].rel)];
            if (pos[i] >= end[i]) return;
        }

        while (true) {
            // --- Leapfrog: seek every cursor to the running maximum until all agree ---
            std::int64_t target = act[0].col[pos[0]];
            for (std::size_t i = 1; i < k; ++i) target = std::max(target, act[i].col[pos[i]]);
            bool agreed = false;
            while (!agreed) {
                agreed = true;
                for (std::size_t i = 0; i < k; ++i) {
                    const std::int64_t* col = act[i].col;
                    pos[i] = std::lower_bound(col + pos[i], col + end[i], target) - col;
                    ++steps;
                    if (pos[i] == end[i]) return;
                    if (col[pos[i]] > target) {
                        target = col[pos[i]];
                        agreed = false;
                    }
                }
            }

            // --- Bind: narrow every active range to [first, last) of the value ---
            std::vector<std::int64_t> saved_lo(k);
            std::vector<std::int64_t> saved_hi(k);
            std::vector<std::int64_t> next(k);
            for (std::size_t i = 0; i < k; ++i) {
                std::size_t r = static_cast<std::size_t>(act[i].rel);
                const std::int64_t* col = act[i].col;
                next[i] = std::upper_bound(col + pos[i], col + end[i], target) - col;
                saved_lo[i] = lo_[r];
                saved_hi[i] = hi_[r];
                lo_[r] = pos[i];
                hi_[r] = next[i];
            }
            binding_[static_cast<std::size_t>(var)] = target;
            search(var + 1);

            // --- Restore EVERY range first, then move past the value ---
            bool exhausted = false;
            for (std::size_t i = 0; i < k; ++i) {
                std::size_t r = static_cast<std::size_t>(act[i].rel);
                lo_[r] = saved_lo[i];
                hi_[r] = saved_hi[i];
                pos[i] = next[i];
                exhausted = exhausted || pos[i] == end[i];
            }
            if (exhausted) return;
        }
    }

    // --- Last variable in bulk (the Python hash terminal) ---
    void terminal(int var, const std::vector<Active>& act) {
        ++terminal_calls;
        const std::size_t k = act.size();
        std::vector<char> is_active(rels_.size(), 0);
        std::size_t smallest = 0;
        for (std::size_t i = 0; i < k; ++i) {
            std::size_t r = static_cast<std::size_t>(act[i].rel);
            is_active[r] = 1;
            if (hi_[r] - lo_[r] < hi_[static_cast<std::size_t>(act[smallest].rel)] - lo_[static_cast<std::size_t>(act[smallest].rel)]) {
                smallest = i;
            }
            if (hi_[r] <= lo_[r]) return;
        }
        std::uint64_t base = remaining_product(&is_active);
        if (base == 0) return;

        const std::size_t rs = static_cast<std::size_t>(act[smallest].rel);
        const std::int64_t* small_col = act[smallest].col;
        std::int64_t p = lo_[rs];
        const std::int64_t small_end = hi_[rs];
        while (p < small_end) {
            std::int64_t value = small_col[p];
            std::int64_t run_end = std::upper_bound(small_col + p, small_col + small_end, value) - small_col;
            std::uint64_t mult = checked_mul(base, static_cast<std::uint64_t>(run_end - p));
            for (std::size_t i = 0; i < k && mult > 0; ++i) {
                if (i == smallest) continue;
                std::size_t r = static_cast<std::size_t>(act[i].rel);
                const std::int64_t* col = act[i].col;
                std::int64_t first = std::lower_bound(col + lo_[r], col + hi_[r], value) - col;
                std::int64_t last = std::upper_bound(col + first, col + hi_[r], value) - col;
                steps += 2;
                mult = last > first ? checked_mul(mult, static_cast<std::uint64_t>(last - first)) : 0;
            }
            if (mult > 0) {
                binding_[static_cast<std::size_t>(var)] = value;
                sink_.emit(binding_.data(), mult);
            }
            p = run_end;
        }
    }

    const std::vector<SortedRelation>& rels_;
    int num_vars_;
    bool hash_terminal_;
    BindingSink& sink_;
    std::vector<std::int64_t> lo_;
    std::vector<std::int64_t> hi_;
    std::vector<std::int64_t> binding_;
    std::vector<std::vector<Active>> active_;
};

// ==========================================================================
// 4. Leapfrog Triejoin
// ==========================================================================
JoinResult leapfrog_triejoin(const JoinInput& input, Diagnostics& diagnostics) {
    const auto& relations = input.relations;
    bool hash_terminal = input.params.get_int("use_hash_terminal", 1) != 0;
    PhaseTimer timer(diagnostics);

    // --- Validate: no attribute twice in one relation (R(A, A) is rejected) ---
    std::set<std::string> all_vars;
    for (const auto& rel : relations) {
        std::set<std::string> seen;
        for (const auto& c : rel.column_names) {
            if (!seen.insert(c).second) {
                throw InvalidArgument("relation '" + rel.name + "' repeats attribute '" + c + "'");
            }
            all_vars.insert(c);
        }
    }

    // --- Plan Phase ---
    timer.start("plan");
    std::vector<std::string> order = input.variable_order.empty() ? connected_variable_order(relations)
                                                                   : input.variable_order;
    timer.stop("plan");
    std::set<std::string> order_set(order.begin(), order.end());
    if (order_set != all_vars || order.size() != all_vars.size()) {
        throw InvalidArgument("variable_order must list every query variable exactly once");
    }
    if (static_cast<int>(order.size()) > MAX_VARIABLES) {
        throw InvalidArgument("at most 256 variables are supported");
    }
    std::map<std::string, int> var_index;
    for (int v = 0; v < static_cast<int>(order.size()); ++v) var_index[order[v]] = v;

    BindingSink sink(input.mode, input.output_budget, order);

    // --- SAFETY GUARD: any empty relation -> empty result ---
    bool any_empty = std::any_of(relations.begin(), relations.end(), [](const Relation& r) { return r.num_rows == 0; });

    // --- Sort Phase (copies; inputs untouched) ---
    timer.start("sort");
    std::vector<SortedRelation> sorted;
    if (!any_empty) {
        for (const auto& rel : relations) sorted.push_back(sort_relation(rel, var_index));
    }
    timer.stop("sort");

    // --- Search Phase ---
    timer.start("search");
    std::int64_t steps = 0;
    std::int64_t terminal_calls = 0;
    if (!any_empty) {
        LeapfrogSearch search(sorted, static_cast<int>(order.size()), hash_terminal, sink);
        search.run();
        steps = search.steps;
        terminal_calls = search.terminal_calls;
    }
    timer.stop("search");

    std::string order_text;
    for (const auto& v : order) order_text += (order_text.empty() ? "" : ",") + v;
    diagnostics.info["variable_order"] = order_text;
    diagnostics.set_counter("leapfrog_steps", steps);
    diagnostics.set_counter("hash_terminal_calls", terminal_calls);
    diagnostics.set_counter("use_hash_terminal", hash_terminal ? 1 : 0);
    JoinResult result = sink.finish();
    diagnostics.set_counter("factorised_results", static_cast<std::int64_t>(result.multiplicity.size()));
    return result;
}

const AlgorithmRegistrar register_lftj({
    "lftj",
    AlgorithmKind::multiway,
    "Leapfrog Triejoin: worst-case optimal multi-way join over sorted columns with range cursors",
    {OutputMode::count, OutputMode::materialise, OutputMode::factorised},
    {{"use_hash_terminal", 1, "1 = bind the last variable in bulk (Python hash terminal), 0 = plain leapfrog"}},
    &leapfrog_triejoin,
});

} // namespace
} // namespace fj
