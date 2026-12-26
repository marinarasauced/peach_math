// =================================================================================================
// algebraic.hpp
//
// Date : 2026-12-04
// Created by : Marina NELSON
//
// This file contains the common algebraic requirements of the math structures.
//
// =================================================================================================

#pragma once

#include <concepts>

#include "peach_math/qualifiers.hpp"


namespace peach::math {

    /**
     * @brief Requirements on a type that gets the derived algebraic operators.
     * 
     * @tparam T Type to check.
     */
    template <typename T>
    concept Algebraic = 
        T::ALGEBRAIC
     && requires(
            const T& a,
            typename T::Scalar k
        )
        {
            { a + a } -> std::same_as<T>;
            { a * k } -> std::same_as<T>;
        };


    template <Algebraic T>
    PEACH_HD PEACH_FORCEINLINE constexpr T operator*(typename T::Scalar k, const T& a) { return a * k; }

    template <Algebraic T>
    PEACH_HD PEACH_FORCEINLINE constexpr T operator-(const T& a) { return a * static_cast<typename T::Scalar>(-1); }

    template <Algebraic T>
    PEACH_HD PEACH_FORCEINLINE constexpr T operator-(const T& a, const T& b) { return a + -b; }

    template <Algebraic T>
    PEACH_HD PEACH_FORCEINLINE constexpr T& operator+=(T& a, const T& b) { return a = a + b; }

    template <Algebraic T>
    PEACH_HD PEACH_FORCEINLINE constexpr T& operator-=(T& a, const T& b) { return a = a + -b; }

} // namespace peach::math
