#include <cstdint>
extern "C" // Opt-in estimate only. Some backends report wall time in ms, others in us.
// Never replace a delayed original with the current time or mix clock modes.
std::int64_t estimate_capture_ns(std::int64_t backend, std::int64_t arrival,
                                 std::int64_t exposure_us, std::int64_t global_ns,
                                 std::int64_t wall_ns) {
    const auto epoch = [](std::int64_t v) -> std::int64_t {
        if (v >= 1000000000000LL && v < 4000000000000LL) return v * 1000000LL;
        if (v >= 1000000000000000LL && v < 4000000000000000LL) return v * 1000LL;
        return 0;
    };
    const auto b = epoch(backend);
    const auto a = epoch(arrival);
    if (!a || !b || exposure_us <= 0 || exposure_us > 66500 ||
        b > a + 1000000LL || a - b > 30000000LL || a > wall_ns ||
        wall_ns - a > 50000000LL || global_ns <= wall_ns - 100000000LL ||
        global_ns >= wall_ns + 100000000LL) return 0;
    // Driver timestamp approximates readout start. Optical offset still needs calibration.
    const auto estimate = b - exposure_us * 500LL;
    if (estimate > wall_ns || wall_ns - estimate >= 100000000LL) return 0;
    return estimate;
}

