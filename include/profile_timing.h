#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <ostream>

enum class ProfileSection : std::size_t {
    LinearForward,
    LinearBackward,
    AttentionForward,
    AttentionBackward,
    TiedOutputForward,
    TiedOutputBackward,
    Count
};

namespace profile_detail {

constexpr std::size_t section_count =
    static_cast<std::size_t>(ProfileSection::Count);

struct Registry {
    std::array<std::atomic<std::uint64_t>, section_count> nanoseconds;

    Registry() {
        for (auto& value : nanoseconds) {
            value.store(0, std::memory_order_relaxed);
        }
    }
};

inline Registry& registry() {
    static Registry instance;
    return instance;
}

} // namespace profile_detail

inline bool profile_timing_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("TRANS_POSIT_PROFILE");
        return value != nullptr && value[0] != '\0' &&
               !(value[0] == '0' && value[1] == '\0');
    }();
    return enabled;
}

inline void reset_profile_timings() {
    for (auto& value : profile_detail::registry().nanoseconds) {
        value.store(0, std::memory_order_relaxed);
    }
}

class ScopedProfileTimer {
public:
    explicit ScopedProfileTimer(ProfileSection section)
        : section_(section),
          enabled_(profile_timing_enabled()),
          start_(enabled_ ? Clock::now() : Clock::time_point{}) {}

    ScopedProfileTimer(const ScopedProfileTimer&) = delete;
    ScopedProfileTimer& operator=(const ScopedProfileTimer&) = delete;

    ~ScopedProfileTimer() {
        stop();
    }

    void stop() {
        if (!enabled_) {
            return;
        }

        const auto elapsed =
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now() - start_
            ).count();
        profile_detail::registry().nanoseconds[
            static_cast<std::size_t>(section_)
        ].fetch_add(static_cast<std::uint64_t>(elapsed),
                    std::memory_order_relaxed);
        enabled_ = false;
    }

private:
    using Clock = std::chrono::steady_clock;

    ProfileSection section_;
    bool enabled_;
    Clock::time_point start_;
};

inline void print_profile_report(std::ostream& output, double batch_seconds) {
    constexpr std::array<const char*, profile_detail::section_count> labels = {
        "linear_forward",
        "linear_backward",
        "attention_forward_core",
        "attention_backward_core",
        "tied_output_forward",
        "tied_output_backward"
    };

    const auto old_flags = output.flags();
    const auto old_precision = output.precision();
    output << "  [Profile]";

    double measured_seconds = 0.0;
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const std::uint64_t elapsed_ns =
            profile_detail::registry().nanoseconds[i].load(
                std::memory_order_relaxed
            );
        const double elapsed_seconds =
            static_cast<double>(elapsed_ns) / 1.0e9;
        measured_seconds += elapsed_seconds;
        const double percent = batch_seconds > 0.0
            ? 100.0 * elapsed_seconds / batch_seconds
            : 0.0;
        output << " " << labels[i] << "=" << std::fixed
               << std::setprecision(2) << elapsed_seconds << "s("
               << std::setprecision(1) << percent << "%)";
    }

    const double other_seconds =
        std::max(0.0, batch_seconds - measured_seconds);
    const double other_percent = batch_seconds > 0.0
        ? 100.0 * other_seconds / batch_seconds
        : 0.0;
    output << " other=" << std::fixed << std::setprecision(2)
           << other_seconds << "s(" << std::setprecision(1)
           << other_percent << "%)\n";
    output.flags(old_flags);
    output.precision(old_precision);
}
