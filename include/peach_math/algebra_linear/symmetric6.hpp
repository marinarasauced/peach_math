// =================================================================================================
// symmetric6.hpp
//
// Date : 2026-11-18
// Created by : Marina NELSON
//
// This file contains type-generic LDL6 and symmetric Matrix6 structures using portable CUDA
// qualifiers.
//
// References :
// - Featherstone, Rigid Body Dynamics Algorithms (2008), Sec. 9.3.
//
// =================================================================================================

#pragma once

#include "peach_math/algebraic.hpp"
#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/symmetric3.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/qualifiers.hpp"


namespace peach::math {

    /**
     * @brief Block LDLT factorization of a symmetric six by six matrix.
     *
     * @details
     * The matrix is `[P, Q; Q^T, R]`.
     * The pivots of `P` come first, then those of the Schur complement.
     * 
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename T>
    struct Ldl6 {

        using Scalar = T;

        Ldl3<T> angular;
        Matrix3<T> coupling;
        Ldl3<T> schur;


        PEACH_HD PEACH_FORCEINLINE T pivot(int i) const { return i < 3 ? angular.pivots[i] : schur.pivots[i - 3]; }

        PEACH_HD PEACH_FORCEINLINE void solve(Vector3<T> b, Vector3<T> c, Vector3<T>& x, Vector3<T>& y) const {
            y = schur.solve(c - coupling.multiply_vector3_transpose(b));
            x = angular.solve(b) - coupling.multiply_vector3(y);
        }

        PEACH_HD PEACH_FORCEINLINE void solve_array(const T* b, T* out) const {
            Vector3<T> x;
            Vector3<T> y;

            solve(Vector3<T>::from_array(b), Vector3<T>::from_array(b + 3), x, y);
            x.to_array(out);
            y.to_array(out + 3);
        }
    };


    /**
     * @brief Symmetric matrix of six by six scalars.
     *
     * @details
     * The matrix is `[P, Q; Q^T, R]` with three by three blocks.
     * `P` is angular and `R` is linear.
     * 
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename T>
    struct Symmetric6 {

        using Scalar = T;
        static constexpr bool ALGEBRAIC = true;

        Symmetric3<T> angular;
        Matrix3<T> coupling;
        Symmetric3<T> linear;


        PEACH_HD PEACH_FORCEINLINE static constexpr Symmetric6 zero() {
            return {Symmetric3<T>::zero(), Matrix3<T>::zero(), Symmetric3<T>::zero()};
        }

        PEACH_HD PEACH_FORCEINLINE T get(int i, int j) const { return entry(*this, i, j); }
        PEACH_HD PEACH_FORCEINLINE void set(int i, int j, T v) { entry(*this, i, j) = v; }


        PEACH_HD PEACH_FORCEINLINE Ldl6<T> ldlt() const {
            const Ldl3<T> a = angular.ldlt();
            const Vector3<T> q0 = coupling.column(0);
            const Vector3<T> q1 = coupling.column(1);
            const Vector3<T> q2 = coupling.column(2);
            const Vector3<T> w0 = a.solve(q0);
            const Vector3<T> w1 = a.solve(q1);
            const Vector3<T> w2 = a.solve(q2);
            const Symmetric3<T>& r = linear;

            const Symmetric3<T> schur{r.xx - q0.dot(w0), r.yy - q1.dot(w1), r.zz - q2.dot(w2), r.xy - q0.dot(w1), r.xz - q0.dot(w2), r.yz - q1.dot(w2)};
            const Matrix3<T> w{{{w0.x, w1.x, w2.x}, {w0.y, w1.y, w2.y}, {w0.z, w1.z, w2.z}}};

            return {a, w, schur.ldlt()};
        }


        /**
         * @brief Subtracts `k * v * v^T` from this matrix, where `v = [a; b]`.
         *
         * @details
         * Updates the three blocks in place: `angular -= k * a * a^T`,
         * `coupling -= k * a * b^T`, and `linear -= k * b * b^T`.
         * 
         * @param k Scale factor.
         * @param a Angular top part of `v`.
         * @param b Linear bottom part of `v`.
         */

        PEACH_HD PEACH_FORCEINLINE void subtract_scaled_outer(T k, Vector3<T> a, Vector3<T> b) {
            const Vector3<T> ka = a * k;
            const Vector3<T> kb = b * k;

            angular.xx -= ka.x * a.x;
            angular.yy -= ka.y * a.y;
            angular.zz -= ka.z * a.z;
            angular.xy -= ka.x * a.y;
            angular.xz -= ka.x * a.z;
            angular.yz -= ka.y * a.z;

            linear.xx -= kb.x * b.x;
            linear.yy -= kb.y * b.y;
            linear.zz -= kb.z * b.z;
            linear.xy -= kb.x * b.y;
            linear.xz -= kb.x * b.z;
            linear.yz -= kb.y * b.z;

            auto& q = coupling.m;

            q[0][0] -= ka.x * b.x;
            q[0][1] -= ka.x * b.y;
            q[0][2] -= ka.x * b.z;
            q[1][0] -= ka.y * b.x;
            q[1][1] -= ka.y * b.y;
            q[1][2] -= ka.y * b.z;
            q[2][0] -= ka.z * b.x;
            q[2][1] -= ka.z * b.y;
            q[2][2] -= ka.z * b.z;
        }


        PEACH_HD PEACH_FORCEINLINE void to_dense(T out[6][6]) const {
            PEACH_UNROLL
            for (int i = 0; i < 6; ++i) {

                PEACH_UNROLL
                for (int j = 0; j < 6; ++j) {
                    out[i][j] = get(i, j);
                }
            }
        }


        PEACH_HD PEACH_FORCEINLINE friend Symmetric6 operator+(const Symmetric6& a, const Symmetric6& b) {
            return Symmetric6{a.angular + b.angular, a.coupling + b.coupling, a.linear + b.linear};
        }

        PEACH_HD PEACH_FORCEINLINE friend Symmetric6 operator*(const Symmetric6& a, T k) {
            return Symmetric6{a.angular * k, a.coupling * k, a.linear * k};
        }

    private:

        template <typename S>
        PEACH_HD PEACH_FORCEINLINE static auto entry(S& s, int i, int j) -> decltype((s.coupling.m[0][0])) {
            if (i < 3 && j < 3) { return s.angular.*Symmetric3<T>::member(i, j); }
            if (i >= 3 && j >= 3) { return s.linear.*Symmetric3<T>::member(i - 3, j - 3); }
            if (i < 3) { return s.coupling.m[i][j - 3]; }

            return s.coupling.m[j][i - 3];
        }
    };

    using Ldl6f = Ldl6<float>;
    using Ldl6d = Ldl6<double>;
    using Symmetric6f = Symmetric6<float>;
    using Symmetric6d = Symmetric6<double>;

} // namespace peach::math
