#pragma once

#include "numeric_types.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace fast_math {

namespace detail {

template <typename T>
inline constexpr bool is_posit16_v = std::is_same_v<std::decay_t<T>, Posit16_Type>;

inline std::uint16_t posit16_bits(const Posit16_Type& x) noexcept {
    return static_cast<std::uint16_t>(x.bits().to_ull() & 0xFFFFu);
}

inline Posit16_Type posit16_from_bits(std::uint16_t bits) noexcept {
    Posit16_Type value;
    value.setbits(static_cast<std::uint64_t>(bits));
    return value;
}

template <typename Fn>
inline const std::array<Posit16_Type, 65536>& posit16_table(Fn&& fn) {
    static const std::array<Posit16_Type, 65536> table = [&]() {
        std::array<Posit16_Type, 65536> result{};
        for (std::uint32_t bits = 0; bits < 65536u; ++bits) {
            result[bits] = fn(posit16_from_bits(static_cast<std::uint16_t>(bits)));
        }
        return result;
    }();
    return table;
}

inline const std::array<Posit16_Type, 65536>& exp_table() {
    return posit16_table([](const Posit16_Type& x) {
        using std::exp;
        return exp(x);
    });
}

inline const std::array<Posit16_Type, 65536>& log_table() {
    return posit16_table([](const Posit16_Type& x) {
        using std::log;
        return log(x);
    });
}

inline const std::array<Posit16_Type, 65536>& tanh_table() {
    return posit16_table([](const Posit16_Type& x) {
        using std::tanh;
        return tanh(x);
    });
}

inline const std::array<Posit16_Type, 65536>& sqrt_table() {
    return posit16_table([](const Posit16_Type& x) {
        using std::sqrt;
        return sqrt(x);
    });
}

} // namespace detail

template <typename T>
inline T exp(const T& x) {
    if constexpr (detail::is_posit16_v<T>) {
        return detail::exp_table()[detail::posit16_bits(x)];
    } else {
        using std::exp;
        return exp(x);
    }
}

template <typename T>
inline T log(const T& x) {
    if constexpr (detail::is_posit16_v<T>) {
        return detail::log_table()[detail::posit16_bits(x)];
    } else {
        using std::log;
        return log(x);
    }
}

template <typename T>
inline T tanh(const T& x) {
    if constexpr (detail::is_posit16_v<T>) {
        return detail::tanh_table()[detail::posit16_bits(x)];
    } else {
        using std::tanh;
        return tanh(x);
    }
}

template <typename T>
inline T sqrt(const T& x) {
    if constexpr (detail::is_posit16_v<T>) {
        return detail::sqrt_table()[detail::posit16_bits(x)];
    } else {
        using std::sqrt;
        return sqrt(x);
    }
}

} // namespace fast_math
