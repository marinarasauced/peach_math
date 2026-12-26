// =================================================================================================
// vector3.hpp
//
// Date : 2026-11-18
// Created by : Marina NELSON
//
// This file contains a type-generic Vector3 structure using portable CUDA qualifiers.
//
// =================================================================================================

#pragma once

#include <cmath>
#include <cstddef>
#include <type_traits>

#include "peach_math/algebraic.hpp"
#include "peach_math/qualifiers.hpp"


namespace peach::math {

    /**
     * @brief Vector of three scalars.
     * 
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename T>
    struct Vector3 {

        using Scalar = T;
        static constexpr bool ALGEBRAIC = true;

        T x;
        T y;
        T z;


        PEACH_HD PEACH_FORCEINLINE static constexpr Vector3 zero() {
            return {T{0}, T{0}, T{0}};
        }


        PEACH_HD PEACH_FORCEINLINE static constexpr Vector3 from_array(const T* array) {
            return {array[0], array[1], array[2]};
        }

        PEACH_HD PEACH_FORCEINLINE void to_array(T* array) const {
            array[0] = x;
            array[1] = y;
            array[2] = z;
        }

        PEACH_HD PEACH_FORCEINLINE constexpr T operator[](std::size_t i) const {
            return i == 0 ? x : (i == 1 ? y : z);
        }


        PEACH_HD PEACH_FORCEINLINE Vector3 cross(Vector3 r) const {
            return {y * r.z - z * r.y, z * r.x - x * r.z, x * r.y - y * r.x};
        }

        PEACH_HD PEACH_FORCEINLINE T dot(Vector3 r) const {
            return x * r.x + y * r.y + z * r.z;
        }

        PEACH_HD PEACH_FORCEINLINE T norm_squared() const { return dot(*this); }
        PEACH_HD PEACH_FORCEINLINE T norm() const {
            if constexpr (std::is_same_v<T, float>) {
                return sqrtf(norm_squared());
            } else {
                return std::sqrt(norm_squared());
            }
        }


        PEACH_HD PEACH_FORCEINLINE friend constexpr Vector3 operator+(Vector3 a, Vector3 b) {
            return Vector3{a.x + b.x, a.y + b.y, a.z + b.z};
        }

        PEACH_HD PEACH_FORCEINLINE friend constexpr Vector3 operator*(Vector3 a, T k) {
            return Vector3{a.x * k, a.y * k, a.z * k};
        }

        PEACH_HD PEACH_FORCEINLINE friend constexpr bool operator==(Vector3 a, Vector3 b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
    };


    using Vector3f = Vector3<float>;
    using Vector3d = Vector3<double>;

} // namespace peach::math
