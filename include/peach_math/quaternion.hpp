// =================================================================================================
// quaternion.hpp
//
// Date : 2026-11-18
// Created by : Marina NELSON
//
// This file contains a generic unit quaternion for three-dimensional orientation,
// rotation-vector exponential map, rotation-matrix conversion, and integration.
//
// =================================================================================================

#pragma once

#include <cmath>
#include <type_traits>

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/qualifiers.hpp"


namespace peach::math {

    /**
     * @brief Unit quaternion (w, x, y, z) for the orientation of a body in the world.
     * 
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename T>
    struct Quaternion {

        using Scalar = T;

        T w;
        T x;
        T y;
        T z;

        PEACH_HD PEACH_FORCEINLINE static constexpr Quaternion identity() {
            return {T{1}, T{0}, T{0}, T{0}};
        }

        PEACH_HD PEACH_FORCEINLINE constexpr T scalar() const { return w; }
        PEACH_HD PEACH_FORCEINLINE constexpr Vector3<T> vector3() const { return {x, y, z}; }

        PEACH_HD PEACH_FORCEINLINE constexpr Quaternion conjugate() const {
            return {w, -x, -y, -z};
        }

        PEACH_HD PEACH_FORCEINLINE Quaternion normalized() const {
            const T norm_sq = w * w + x * x + y * y + z * z;
            if constexpr (std::is_same_v<T, float>) {
                if (!(norm_sq > 0.0f)) { return identity(); }
                const float k = 1.0f / sqrtf(norm_sq);
                return {w * k, x * k, y * k, z * k};
            } else {
                const T norm = std::sqrt(norm_sq);
                if (!(norm > T{1.0e-12})) { return identity(); }
                return {w / norm, x / norm, y / norm, z / norm};
            }
        }


        PEACH_HD PEACH_FORCEINLINE Vector3<T> to_world(Vector3<T> v) const {
            const Vector3<T> u = vector3();
            const Vector3<T> t = u.cross(v) * T{2};

            return v + t * w + u.cross(t);
        }

        PEACH_HD PEACH_FORCEINLINE Vector3<T> to_body(Vector3<T> v) const {
            return conjugate().to_world(v);
        }

        PEACH_HD PEACH_FORCEINLINE static Quaternion from_rotation_vector(Vector3<T> phi) {
            const T theta2 = phi.norm_squared();
            T s;
            T c;
            T k;

            if constexpr (std::is_same_v<T, float>) {
                const float theta = sqrtf(theta2);
                const float half = 0.5f * theta;
                PEACH_SINCOSF(half, s, c);
                constexpr float SMALL_ANGLE_SQ = 3.45266983e-4f;
                k = theta2 > SMALL_ANGLE_SQ ? s / theta : 0.5f - theta2 / 48.0f;
            } else {
                const T theta = std::sqrt(theta2);
                const T half = T{0.5} * theta;
                PEACH_SINCOS(half, s, c);
                constexpr T SMALL_ANGLE_SQ = T{1.0e-8};
                k = theta2 > SMALL_ANGLE_SQ ? s / theta : T{0.5} - theta2 / T{48};
            }

            return {c, phi.x * k, phi.y * k, phi.z * k};
        }

        template <typename M>
        PEACH_HD PEACH_FORCEINLINE static Quaternion from_rotation(const M& rotation) {
            const T tr = rotation.trace();
            Quaternion q{};
            if (tr > T{0}) {
                const T s = T{2} * std::sqrt(tr + T{1});
                q.w = T{0.25} * s;
                q.x = (rotation(2, 1) - rotation(1, 2)) / s;
                q.y = (rotation(0, 2) - rotation(2, 0)) / s;
                q.z = (rotation(1, 0) - rotation(0, 1)) / s;
            } else if (rotation(0, 0) > rotation(1, 1) && rotation(0, 0) > rotation(2, 2)) {
                const T s = T{2} * std::sqrt(T{1} + rotation(0, 0) - rotation(1, 1) - rotation(2, 2));
                q.w = (rotation(2, 1) - rotation(1, 2)) / s;
                q.x = T{0.25} * s;
                q.y = (rotation(0, 1) + rotation(1, 0)) / s;
                q.z = (rotation(0, 2) + rotation(2, 0)) / s;
            } else if (rotation(1, 1) > rotation(2, 2)) {
                const T s = T{2} * std::sqrt(T{1} + rotation(1, 1) - rotation(0, 0) - rotation(2, 2));
                q.w = (rotation(0, 2) - rotation(2, 0)) / s;
                q.x = (rotation(0, 1) + rotation(1, 0)) / s;
                q.y = T{0.25} * s;
                q.z = (rotation(1, 2) + rotation(2, 1)) / s;
            } else {
                const T s = T{2} * std::sqrt(T{1} + rotation(2, 2) - rotation(0, 0) - rotation(1, 1));
                q.w = (rotation(1, 0) - rotation(0, 1)) / s;
                q.x = (rotation(0, 2) + rotation(2, 0)) / s;
                q.y = (rotation(1, 2) + rotation(2, 1)) / s;
                q.z = T{0.25} * s;
            }
            q = q.normalized();
            if (q.w < T{0}) {
                q.w = -q.w;
                q.x = -q.x;
                q.y = -q.y;
                q.z = -q.z;
            }

            return q;
        }

        PEACH_HD PEACH_FORCEINLINE Quaternion integrate(Vector3<T> omega_body, T dt) const {
            return (*this * from_rotation_vector(omega_body * dt)).normalized();
        }

        PEACH_HD PEACH_FORCEINLINE Matrix3<T> to_matrix3() const {
            const T xx = x * x;
            const T yy = y * y;
            const T zz = z * z;
            const T xy = x * y;
            const T xz = x * z;
            const T yz = y * z;
            const T wx = w * x;
            const T wy = w * y;
            const T wz = w * z;

            return {{
                {T{1} - T{2} * (yy + zz), T{2} * (xy - wz), T{2} * (xz + wy)},
                {T{2} * (xy + wz), T{1} - T{2} * (xx + zz), T{2} * (yz - wx)},
                {T{2} * (xz - wy), T{2} * (yz + wx), T{1} - T{2} * (xx + yy)}
            }};
        }

        PEACH_HD PEACH_FORCEINLINE friend Quaternion operator*(const Quaternion& a, const Quaternion& b) {
            return {
                a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
                a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w
            };
        }
    };


    using Quaternionf = Quaternion<float>;
    using Quaterniond = Quaternion<double>;

} // namespace peach::math
