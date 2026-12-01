#include "fj/registry.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <set>

#include "fj/memory.hpp"
#include "fj/timer.hpp"

#if FJ_HAVE_OPENMP
#include <omp.h>
#endif

namespace fj {

// ==========================================================================
// 1. Storage
// ==========================================================================
// Function-local static, so registration from other files' static
// initialisers is safe whatever order the linker runs them in.
static std::map<std::string, std::unique_ptr<AlgorithmInfo>>& registry_storage() {
    static std::map<std::string, std::unique_ptr<AlgorithmInfo>> storage;
    return storage;
}

void register_algorithm(AlgorithmInfo info) {
    auto& storage = registry_storage();
    std::string name = info.name;
    storage[name] = std::make_unique<AlgorithmInfo>(std::move(info));
}

const AlgorithmInfo& find_algorithm(const std::string& name) {
    auto& storage = registry_storage();
    auto it = storage.find(name);
    if (it == storage.end()) {
        std::string known;
        for (const auto& entry : storage) {
            known += (known.empty() ? "" : ", ") + entry.first;
        }
        throw InvalidArgument("unknown algorithm '" + name + "' (registered: " + known + ")");
    }
    return *it->second;
}

std::vector<const AlgorithmInfo*> list_algorithms() {
    std::vector<const AlgorithmInfo*> out;
    for (const auto& entry : registry_storage()) {
        out.push_back(entry.second.get());
    }
    return out;
}

// ==========================================================================
// 2. Input Validation
// ==========================================================================
static void validate_input(const AlgorithmInfo& info, const JoinInput& input) {
    // --- Mode supported? ---
    if (std::find(info.modes.begin(), info.modes.end(), input.mode) == info.modes.end()) {
        throw InvalidArgument("algorithm '" + info.name + "' does not support mode '" +
                              output_mode_name(input.mode) + "'");
    }

    // --- Parameters known? (catches typos such as num_partition) ---
    std::set<std::string> known;
    for (const auto& spec : info.params) {
        known.insert(spec.name);
    }
    for (const auto& entry : input.params.values()) {
        if (!known.count(entry.first)) {
            throw InvalidArgument("algorithm '" + info.name + "' has no parameter '" + entry.first + "'");
        }
    }

    if (input.threads < 1) {
        throw InvalidArgument("threads must be at least 1");
    }

    // --- Shape of the query ---
    if (info.kind == AlgorithmKind::binary) {
        if (input.relations.size() != 2) {
            throw InvalidArgument("binary join '" + info.name + "' needs exactly 2 relations");
        }
        if (input.left_keys.empty() || input.left_keys.size() != input.right_keys.size()) {
            throw InvalidArgument("left and right keys must be non-empty and the same length");
        }
        if (input.left_keys.size() > 2) {
            throw InvalidArgument("keys have at most 2 columns");
        }
        for (const auto& key : input.left_keys) {
            input.relations[0].column_index(key);
        }
        for (const auto& key : input.right_keys) {
            input.relations[1].column_index(key);
        }
    } else if (input.relations.empty()) {
        throw InvalidArgument("multi-way join '" + info.name + "' needs at least 1 relation");
    }
}

// ==========================================================================
// 3. Run
// ==========================================================================
JoinResult run_algorithm(const std::string& name, const JoinInput& input, Diagnostics& diagnostics) {
    const AlgorithmInfo& info = find_algorithm(name);
    validate_input(info, input);

#if FJ_HAVE_OPENMP
    omp_set_num_threads(input.threads);
#endif
    diagnostics.set_counter("threads", input.threads);
    diagnostics.info["algorithm"] = info.name;
    diagnostics.info["mode"] = output_mode_name(input.mode);

    PhaseTimer timer(diagnostics);
    timer.start("kernel");
    JoinResult result = info.function(input, diagnostics);
    timer.stop("kernel");

    diagnostics.peak_rss_bytes = peak_rss_bytes();
    return result;
}

} // namespace fj
