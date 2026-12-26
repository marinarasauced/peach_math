// =================================================================================================
// rotation.hpp
//
// Date : 2026-11-18
// Created by : Marina NELSON
//
// This file contains the coordinate-axis rotations (`Axis`, `AxisRotation`), symmetric-matrix
// congruence transforms, and SO(3) exponential, logarithmic, and rotation integral maps.
//
// References :
// - Hartley et al., Contact-Aided Invariant Extended Kalman Filtering for Robot State
//   Estimation (2020).
//
// =================================================================================================

#pragma once

#include <cmath>
#include <type_traits>

#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/qualifiers.hpp"
#include "peach_math/quaternion.hpp"


namespace peach::math {

    namespace impl {

        template <typename T>
        PEACH_HD PEACH_FORCEINLINE constexpr T component(Vector3<T> v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }

        template <typename T>
        PEACH_HD PEACH_FORCEINLINE constexpr Vector3<T> with_components(int i, T a, int j, T b, T c) {
            const auto at = [&](int n) { return n == i ? a : (n == j ? b : c); };

            return {at(0), at(1), at(2)};
        }

    } // namespace impl


    /**
     * @brief Coordinate axis with index `I`.
     * 
     * @details
     * `J` and `K` are the next indices in cyclic order, so that `e_I x e_J = e_K`.
     *
     * @tparam I Index of the axis ; i.e., 0 for x, 1 for y, 2 for z.
     */
    template <int I>
    struct Axis {

        static constexpr int INDEX = I;
        static constexpr int J = (I + 1) % 3;
        static constexpr int K = (I + 2) % 3;

        template <typename T = float>
        PEACH_HD PEACH_FORCEINLINE static constexpr Vector3<T> unit() { return impl::with_components(I, T{1}, J, T{0}, T{0}); }

        template <typename T>
        PEACH_HD PEACH_FORCEINLINE static constexpr T component(Vector3<T> v) { return impl::component(v, I); }

        template <typename T>
        PEACH_HD PEACH_FORCEINLINE static Vector3<T> symmetric_column(const Symmetric3<T>& s) { return {s.get(0, I), s.get(1, I), s.get(2, I)}; }

        template <typename T>
        PEACH_HD PEACH_FORCEINLINE static constexpr Vector3<T> add_component(Vector3<T> v, T x) {
            return impl::with_components(I, impl::component(v, I) + x, J, impl::component(v, J), impl::component(v, K));
        }

        template <typename T>
        PEACH_HD PEACH_FORCEINLINE static constexpr Vector3<T> cross_axis(Vector3<T> a) {
            return impl::with_components(I, T{0}, J, impl::component(a, K), -impl::component(a, J));
        }

        template <typename T>
        PEACH_HD PEACH_FORCEINLINE static Symmetric3<T> symmetric_to_parent(T cos, T sin, const Symmetric3<T>& m) {
            const T cc = cos * cos;
            const T ss = sin * sin;
            const T cs = cos * sin;
            const T ii = m.get(I, I);
            const T jj = m.get(J, J);
            const T kk = m.get(K, K);
            const T ij = m.get(I, J);
            const T ik = m.get(I, K);
            const T jk = m.get(J, K);
            const T two_cs_jk = T{2} * cs * jk;

            Symmetric3<T> out{};

            out.set(I, I, ii);
            out.set(J, J, cc * jj - two_cs_jk + ss * kk);
            out.set(K, K, ss * jj + two_cs_jk + cc * kk);
            out.set(I, J, cos * ij - sin * ik);
            out.set(I, K, sin * ij + cos * ik);
            out.set(J, K, cs * (jj - kk) + (cc - ss) * jk);

            return out;
        }

        template <typename T>
        PEACH_HD PEACH_FORCEINLINE static Vector3<T> to_child(T cos, T sin, Vector3<T> v) {
            const T vj = impl::component(v, J);
            const T vk = impl::component(v, K);

            return impl::with_components(I, impl::component(v, I), J, cos * vj + sin * vk, cos * vk - sin * vj);
        }

        template <typename T>
        PEACH_HD PEACH_FORCEINLINE static Vector3<T> to_parent(T cos, T sin, Vector3<T> v) {
            const T vj = impl::component(v, J);
            const T vk = impl::component(v, K);

            return impl::with_components(I, impl::component(v, I), J, cos * vj - sin * vk, cos * vk + sin * vj);
        }
    };


    using AxisX = Axis<0>;
    using AxisY = Axis<1>;
    using AxisZ = Axis<2>;


    /**
     * @brief Coordinate rotation from parent to child coordinates by an angle about a coordinate axis.
     * 
     * @tparam A Axis type ; i.e., one of AxisX, AxisY, AxisZ.
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename A, typename T = float>
    struct AxisRotation {

        using Scalar = T;

        T cos;
        T sin;

        PEACH_HD PEACH_FORCEINLINE static AxisRotation from_angle(T q) {
            T s;
            T c;

            if constexpr (std::is_same_v<T, float>) {
                PEACH_SINCOSF(q, s, c);
            } else {
                PEACH_SINCOS(q, s, c);
            }

            return {c, s};
        }
    };

    template <typename A>
    using AxisRotationf = AxisRotation<A, float>;

    template <typename A>
    using AxisRotationd = AxisRotation<A, double>;

    template <typename A, typename T>
    PEACH_HD PEACH_FORCEINLINE Symmetric3<T> symmetric_to_parent(const AxisRotation<A, T>& r, const Symmetric3<T>& s) {
        return A::symmetric_to_parent(r.cos, r.sin, s);
    }

    template <typename A, typename T>
    PEACH_HD PEACH_FORCEINLINE Vector3<T> to_child(const AxisRotation<A, T>& r, std::type_identity_t<Vector3<T>> v) {
        return A::to_child(r.cos, r.sin, v);
    }

    template <typename A, typename T>
    PEACH_HD PEACH_FORCEINLINE Vector3<T> to_parent(const AxisRotation<A, T>& r, std::type_identity_t<Vector3<T>> v) {
        return A::to_parent(r.cos, r.sin, v);
    }

    template <typename A, typename T>
    PEACH_HD PEACH_FORCEINLINE Matrix3<T> to_matrix3(const AxisRotation<A, T>& r) {
        const Vector3<T> ex = to_child(r, Vector3<T>{T{1}, T{0}, T{0}});
        const Vector3<T> ey = to_child(r, Vector3<T>{T{0}, T{1}, T{0}});
        const Vector3<T> ez = to_child(r, Vector3<T>{T{0}, T{0}, T{1}});

        return {{{ex.x, ey.x, ez.x}, {ex.y, ey.y, ez.y}, {ex.z, ey.z, ez.z}}};
    }


    template <typename T>
    PEACH_HD PEACH_FORCEINLINE Symmetric3<T> symmetric_to_parent(const Matrix3<T>& e, const Symmetric3<T>& s) {
        const Vector3<T> c0{e.m[0][0], e.m[1][0], e.m[2][0]};
        const Vector3<T> c1{e.m[0][1], e.m[1][1], e.m[2][1]};
        const Vector3<T> c2{e.m[0][2], e.m[1][2], e.m[2][2]};
        const Vector3<T> sc0 = s.multiply_vector3(c0);
        const Vector3<T> sc1 = s.multiply_vector3(c1);
        const Vector3<T> sc2 = s.multiply_vector3(c2);

        return {c0.dot(sc0), c1.dot(sc1), c2.dot(sc2), c0.dot(sc1), c0.dot(sc2), c1.dot(sc2)};
    }

    template <typename T>
    PEACH_HD PEACH_FORCEINLINE Vector3<T> to_child(const Matrix3<T>& e, std::type_identity_t<Vector3<T>> v) { return e.multiply_vector3(v); }

    template <typename T>
    PEACH_HD PEACH_FORCEINLINE Vector3<T> to_parent(const Matrix3<T>& e, std::type_identity_t<Vector3<T>> v) { return e.multiply_vector3_transpose(v); }

    template <typename T>
    PEACH_HD PEACH_FORCEINLINE Matrix3<T> to_matrix3(const Matrix3<T>& e) { return e; }


    /**
     * @brief Returns the 3 by 3 skew-symmetric matrix of `v`.
     * 
     * @tparam M Matrix type with `zero()` and `operator()(r, c)`.
     * @tparam V Vector type with `operator[](i)`.
     */
    template <typename M, typename V>
    PEACH_HD constexpr M skew_matrix(
        const V& v
    )
    {
        M s = M::zero();
        s(0, 1) = -v[2];
        s(0, 2) = v[1];
        s(1, 0) = v[2];
        s(1, 2) = -v[0];
        s(2, 0) = -v[1];
        s(2, 1) = v[0];

        return s;
    }


    /**
     * @brief Returns the rotation matrix `R_z(yaw) * R_y(pitch) * R_x(roll)`.
     */
    PEACH_HD inline Matrix3d rotation_from_euler_zyx(
        double roll,
        double pitch,
        double yaw
    )
    {
        const double cr = std::cos(roll);
        const double sr = std::sin(roll);
        const double cp = std::cos(pitch);
        const double sp = std::sin(pitch);
        const double cy = std::cos(yaw);
        const double sy = std::sin(yaw);

        Matrix3d r = Matrix3d::identity();
        r(0, 0) = cy * cp;
        r(0, 1) = cy * sp * sr - sy * cr;
        r(0, 2) = cy * sp * cr + sy * sr;
        r(1, 0) = sy * cp;
        r(1, 1) = sy * sp * sr + cy * cr;
        r(1, 2) = sy * sp * cr - cy * sr;
        r(2, 0) = -sp;
        r(2, 1) = cp * sr;
        r(2, 2) = cp * cr;

        return r;
    }


    namespace impl {

        PEACH_HD inline Matrix3d so3_series(
            const Vector3d& phi,
            double c0,
            double a,
            double b
        )
        {
            const Matrix3d k = skew_matrix<Matrix3d>(phi);

            return Matrix3d::identity() * c0 + k * a + (k * k) * b;
        }

    } // namespace impl


    /**
     * @brief Maps a rotation vector to a rotation matrix via the exponential map `exp([phi]_x)`.
     */
    PEACH_HD inline Matrix3d rotation_from_vector(
        const Vector3d& phi
    )
    {
        const double theta2 = phi.norm_squared();
        if (theta2 > 1.0e-4) {
            const double theta = std::sqrt(theta2);

            return impl::so3_series(phi, 1.0, std::sin(theta) / theta, (1.0 - std::cos(theta)) / theta2);
        }

        return impl::so3_series(phi, 1.0, 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0, 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0);
    }


    /**
     * @brief Returns the first rotation integral `Gamma_1(phi)`.
     */
    PEACH_HD inline Matrix3d rotation_first_integral(
        const Vector3d& phi
    )
    {
        const double theta2 = phi.norm_squared();
        if (theta2 > 1.0e-4) {
            const double theta = std::sqrt(theta2);

            return impl::so3_series(phi, 1.0, (1.0 - std::cos(theta)) / theta2, (theta - std::sin(theta)) / (theta2 * theta));
        }

        return impl::so3_series(phi, 1.0, 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0, (1.0 / 6.0) - theta2 / 120.0 + (theta2 * theta2) / 5040.0);
    }


    /**
     * @brief Returns the second rotation integral `Gamma_2(phi)`.
     */
    PEACH_HD inline Matrix3d rotation_second_integral(
        const Vector3d& phi
    )
    {
        const double theta2 = phi.norm_squared();
        if (theta2 > 1.0e-2) {
            const double theta = std::sqrt(theta2);

            return impl::so3_series(phi, 0.5, (theta - std::sin(theta)) / (theta2 * theta), (theta2 + 2.0 * std::cos(theta) - 2.0) / (2.0 * theta2 * theta2));
        }

        return impl::so3_series(phi, 0.5, (1.0 / 6.0) - theta2 / 120.0 + (theta2 * theta2) / 5040.0, (1.0 / 24.0) - theta2 / 720.0 + (theta2 * theta2) / 40320.0);
    }


    /**
     * @brief Maps an orthonormal rotation matrix to a rotation vector via the logarithm.
     */
    PEACH_HD inline Vector3d rotation_to_vector(
        const Matrix3d& rotation
    )
    {
        const double raw = 0.5 * (rotation.trace() - 1.0);
        const double clamped = raw > -1.0 ? raw : -1.0;
        const double cos_theta = clamped < 1.0 ? clamped : 1.0;
        const double theta = std::acos(cos_theta);
        const Vector3d vee{
            0.5 * (rotation(2, 1) - rotation(1, 2)),
            0.5 * (rotation(0, 2) - rotation(2, 0)),
            0.5 * (rotation(1, 0) - rotation(0, 1))
        };
        if (theta < 1.0e-7) {
            return vee * (1.0 + theta * theta / 6.0);
        }
        if (theta < 3.14159265358979323846 - 1.0e-5) {
            return vee * (theta / std::sin(theta));
        }

        const Quaterniond q = Quaterniond::from_rotation(rotation);
        const Vector3d axis{q.x, q.y, q.z};
        const double norm = axis.norm();
        if (!(norm > 1.0e-12)) {
            return Vector3d{};
        }

        return axis * (theta / norm);
    }

} // namespace peach::math
