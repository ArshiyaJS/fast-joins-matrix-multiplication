#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "fj/relation.hpp"
#include "fj/result.hpp"

namespace fj {

// ==========================================================================
// 1. Parameters (the C++ twin of kwargs.get('num_partitions', 8))
// ==========================================================================
struct ParamSpec {
    std::string name;
    double default_value;
    std::string description;
};

class Params {
public:
    Params() = default;
    explicit Params(std::map<std::string, double> values) : values_(std::move(values)) {}

    bool has(const std::string& name) const { return values_.count(name) > 0; }

    double get_double(const std::string& name, double default_value) const {
        auto it = values_.find(name);
        return it == values_.end() ? default_value : it->second;
    }

    std::int64_t get_int(const std::string& name, std::int64_t default_value) const {
        auto it = values_.find(name);
        if (it == values_.end()) {
            return default_value;
        }
        double value = it->second;
        if (value != static_cast<double>(static_cast<std::int64_t>(value))) {
            throw InvalidArgument("parameter '" + name + "' must be an integer");
        }
        return static_cast<std::int64_t>(value);
    }

    const std::map<std::string, double>& values() const { return values_; }

private:
    std::map<std::string, double> values_;
};

// ==========================================================================
// 2. JoinInput (everything an algorithm receives)
// ==========================================================================
// binary:   relations = {left, right}; left_keys / right_keys name the key
//           column(s) (1 column, or 2 for a composite key)
// multiway: relations = every relation in the query; column names ARE the
//           variable names; variable_order may be empty (algorithm decides)

enum class AlgorithmKind { binary, multiway };

struct JoinInput {
    std::vector<Relation> relations;
    std::vector<std::string> left_keys;
    std::vector<std::string> right_keys;
    std::vector<std::string> variable_order;
    OutputMode mode = OutputMode::count;
    std::uint64_t output_budget = 0;
    int threads = 1;
    Params params;
};

using JoinFunction = JoinResult (*)(const JoinInput& input, Diagnostics& diagnostics);

// ==========================================================================
// 3. Registry (name -> algorithm function + parameter schema)
// ==========================================================================
struct AlgorithmInfo {
    std::string name;
    AlgorithmKind kind = AlgorithmKind::binary;
    std::string description;
    std::vector<OutputMode> modes;
    std::vector<ParamSpec> params;
    JoinFunction function = nullptr;
};

void register_algorithm(AlgorithmInfo info);
const AlgorithmInfo& find_algorithm(const std::string& name);
std::vector<const AlgorithmInfo*> list_algorithms();

// Validates the input against the algorithm's schema, sets the thread count,
// runs it, and records total kernel time and peak RSS.
JoinResult run_algorithm(const std::string& name, const JoinInput& input, Diagnostics& diagnostics);

// --- Self-registration: one static AlgorithmRegistrar per algorithm file ---
struct AlgorithmRegistrar {
    explicit AlgorithmRegistrar(AlgorithmInfo info) { register_algorithm(std::move(info)); }
};

} // namespace fj
