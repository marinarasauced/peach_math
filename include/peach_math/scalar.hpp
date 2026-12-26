// =================================================================================================
// scalar.hpp
//
// Date : 2026-12-19
// Created by : Marina NELSON
//
// This file contains scalar utility functions using portable CUDA qualifiers.
//
// =================================================================================================

#pragma once

#include "peach_math/qualifiers.hpp"


namespace peach::math {

    /**
     * @brief Clamps a value between a lower bound and an upper bound.
     * 
     * @param value Value to clamp.
     * @param lower Lower bound.
     * @param upper Upper bound.
     */
    PEACH_HD PEACH_FORCEINLINE constexpr float clamp(
        float value,
        float lower,
        float upper
    )
    {
        const float clamped = value > lower ? value : lower;

        return clamped < upper ? clamped : upper;
    }

} // namespace peach::math
