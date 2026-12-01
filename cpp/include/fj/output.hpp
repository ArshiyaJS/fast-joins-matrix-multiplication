#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "fj/checked_math.hpp"
#include "fj/errors.hpp"
#include "fj/result.hpp"

namespace fj {

// ==========================================================================
// Output Sinks
// ==========================================================================
// Algorithms never build their output by hand. They emit matches into a sink,
// and the sink applies the output mode. This keeps the three modes identical
// across every algorithm, which is what makes the timings comparable.
//
// materialise checks the output budget BEFORE growing, so a huge join raises
// OutputTooLarge instead of running out of memory.

inline void check_output_budget(std::uint64_t rows_after, std::uint64_t budget) {
    if (rows_after > budget) {
        throw OutputTooLarge("materialise would produce more than " + std::to_string(budget) +
                             " rows (raise output_budget or use count mode)");
    }
}

// ==========================================================================
// 1. PairSink (binary joins: left row id, right row id)
// ==========================================================================
class PairSink {
public:
    PairSink(OutputMode mode, std::uint64_t output_budget) : mode_(mode), budget_(output_budget) {
        if (mode_ == OutputMode::factorised || mode_ == OutputMode::project) {
            throw InvalidArgument("binary joins support count and materialise modes only, got '" +
                                  output_mode_name(mode_) + "'");
        }
    }

    // --- One matching pair ---
    void emit(std::int64_t left_row, std::int64_t right_row) {
        count_ = checked_add(count_, 1);
        if (mode_ == OutputMode::materialise) {
            check_output_budget(count_, budget_);
            left_rows_.push_back(left_row);
            right_rows_.push_back(right_row);
        }
    }

    // --- Cross product of two blocks with equal keys ---
    // count mode multiplies the block sizes instead of looping.
    void emit_cross(const std::int64_t* left_ids, std::size_t num_left,
                    const std::int64_t* right_ids, std::size_t num_right) {
        std::uint64_t block = checked_mul(num_left, num_right);
        std::uint64_t new_count = checked_add(count_, block);
        if (mode_ == OutputMode::materialise) {
            check_output_budget(new_count, budget_);
            for (std::size_t i = 0; i < num_left; ++i) {
                for (std::size_t j = 0; j < num_right; ++j) {
                    left_rows_.push_back(left_ids[i]);
                    right_rows_.push_back(right_ids[j]);
                }
            }
        }
        count_ = new_count;
    }

    std::uint64_t count() const { return count_; }

    JoinResult finish() {
        JoinResult result;
        result.mode = mode_;
        result.count = count_;
        if (mode_ == OutputMode::materialise) {
            result.column_names = {"left_row", "right_row"};
            result.columns.push_back(std::move(left_rows_));
            result.columns.push_back(std::move(right_rows_));
        }
        return result;
    }

private:
    OutputMode mode_;
    std::uint64_t budget_;
    std::uint64_t count_ = 0;
    std::vector<std::int64_t> left_rows_;
    std::vector<std::int64_t> right_rows_;
};

// ==========================================================================
// 2. BindingSink (multi-way joins: one value per variable + multiplicity)
// ==========================================================================
class BindingSink {
public:
    BindingSink(OutputMode mode, std::uint64_t output_budget, std::vector<std::string> variables)
        : mode_(mode), budget_(output_budget), variables_(std::move(variables)), columns_(variables_.size()) {
        if (mode_ == OutputMode::project) {
            throw InvalidArgument("project mode is reserved for the MM phase");
        }
    }

    // --- One binding that occurs `multiplicity` times in the bag ---
    void emit(const std::int64_t* binding, std::uint64_t multiplicity) {
        if (multiplicity == 0) {
            return;
        }
        std::uint64_t new_count = checked_add(count_, multiplicity);

        if (mode_ == OutputMode::factorised) {
            check_output_budget(multiplicity_.size() + 1, budget_);
            for (std::size_t v = 0; v < columns_.size(); ++v) {
                columns_[v].push_back(binding[v]);
            }
            multiplicity_.push_back(multiplicity);
        } else if (mode_ == OutputMode::materialise) {
            check_output_budget(new_count, budget_);
            for (std::size_t v = 0; v < columns_.size(); ++v) {
                columns_[v].insert(columns_[v].end(), multiplicity, binding[v]);
            }
        }
        count_ = new_count;
    }

    std::uint64_t count() const { return count_; }

    JoinResult finish() {
        JoinResult result;
        result.mode = mode_;
        result.count = count_;
        if (mode_ != OutputMode::count) {
            result.column_names = variables_;
            result.columns = std::move(columns_);
        }
        if (mode_ == OutputMode::factorised) {
            result.multiplicity = std::move(multiplicity_);
        }
        return result;
    }

private:
    OutputMode mode_;
    std::uint64_t budget_;
    std::vector<std::string> variables_;
    std::uint64_t count_ = 0;
    std::vector<std::vector<std::int64_t>> columns_;
    std::vector<std::uint64_t> multiplicity_;
};

} // namespace fj
