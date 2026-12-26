// =================================================================================================
// symmetric3.hpp
//
// Date : 2026-11-18
// Created by : Marina NELSON
//
// This file contains type-generic LDL3 and symmetric Matrix3 structures using portable CUDA
// qualifiers.
//
// =================================================================================================

#pragma once

#include "peach_math/algebraic.hpp"
#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/qualifiers.hpp"


namespace peach::math {

    /**
     * @brief LDLT factorization of a symmetric three by three matrix.
     *
     * @details
     * The factors are `H = L D L^T` with unit lower triangular `L` and diagonal `D`.
     * 
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename T>
    struct Ldl3 {

        using Scalar = T;

        T l10;
        T l20;
        T l21;
        T pivots[3];
        T inverse_pivots[3];


        /**
         * @brief Solves `L y = b` with the unit lower triangular factor.
         * 
         * @tparam `U` is `T` or an `Algebraic` type ; e.g., the columns of a block.
         */
        template <typename U>
        PEACH_HD PEACH_FORCEINLINE void forward(const U* b, U* y) const {
            const U y1 = b[1] - l10 * b[0];

            y[0] = b[0];
            y[1] = y1;
            y[2] = b[2] - l20 * b[0] - l21 * y1;
        }


        /**
         * @brief Solves `L^T x = z` with the unit lower triangular factor.
         * 
         * @tparam `U` is `T` or an `Algebraic` type ; e.g., the columns of a block.
         */
        template <typename U>
        PEACH_HD PEACH_FORCEINLINE void backward(const U* z, U* x) const {
            const U x1 = z[1] - l21 * z[2];

            x[0] = z[0] - l10 * x1 - l20 * z[2];
            x[1] = x1;
            x[2] = z[2];
        }


        /**
         * @brief Solves the factorization.
         */
        PEACH_HD PEACH_FORCEINLINE Vector3<T> solve(Vector3<T> b) const {
            const T v[3] = {b.x, b.y, b.z};
            T y[3];
            T x[3];

            forward(v, y);
            const T z[3] = {y[0] * inverse_pivots[0], y[1] * inverse_pivots[1], y[2] * inverse_pivots[2]};
            backward(z, x);

            return {x[0], x[1], x[2]};
        }
    };


    /**
     * @brief Symmetric matrix of three by three scalars.
     * 
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename T>
    struct Symmetric3 {

        using Scalar = T;
        static constexpr bool ALGEBRAIC = true;

        T xx;
        T yy;
        T zz;
        T xy;
        T xz;
        T yz;


        PEACH_HD PEACH_FORCEINLINE static constexpr Symmetric3 zero() {
            return {T{0}, T{0}, T{0}, T{0}, T{0}, T{0}};
        }


        PEACH_HD PEACH_FORCEINLINE T get(int i, int j) const { return this->*member(i, j); }
        PEACH_HD PEACH_FORCEINLINE void set(int i, int j, T v) { this->*member(i, j) = v; }


        PEACH_HD PEACH_FORCEINLINE Ldl3<T> ldlt() const {
            const T d0 = xx;
            const T d0_inv = T{1} / d0;
            const T l10 = xy * d0_inv;
            const T l20 = xz * d0_inv;
            const T d1 = yy - l10 * xy;
            const T d1_inv = T{1} / d1;
            const T l21 = (yz - l20 * xy) * d1_inv;
            const T d2 = zz - l20 * xz - l21 * (yz - l20 * xy);

            return {l10, l20, l21, {d0, d1, d2}, {d0_inv, d1_inv, T{1} / d2}};
        }


        PEACH_HD PEACH_FORCEINLINE Vector3<T> multiply_vector3(Vector3<T> v) const {
            return {xx * v.x + xy * v.y + xz * v.z, xy * v.x + yy * v.y + yz * v.z, xz * v.x + yz * v.y + zz * v.z};
        }

        PEACH_HD PEACH_FORCEINLINE void multiply_array(const T* x, T* out) const {
            multiply_vector3(Vector3<T>::from_array(x)).to_array(out);
        }


        PEACH_HD PEACH_FORCEINLINE static Symmetric3 from_matrix3(const Matrix3<T>& a) {
            const auto& v = a.m;

            return {v[0][0], v[1][1], v[2][2], static_cast<T>(0.5) * (v[0][1] + v[1][0]), static_cast<T>(0.5) * (v[0][2] + v[2][0]), static_cast<T>(0.5) * (v[1][2] + v[2][1])};
        }

        PEACH_HD PEACH_FORCEINLINE Matrix3<T> to_matrix3() const {
            return {{{xx, xy, xz}, {xy, yy, yz}, {xz, yz, zz}}};
        }


        PEACH_HD PEACH_FORCEINLINE friend constexpr Symmetric3 operator+(const Symmetric3& a, const Symmetric3& b) {
            return Symmetric3{a.xx + b.xx, a.yy + b.yy, a.zz + b.zz, a.xy + b.xy, a.xz + b.xz, a.yz + b.yz};
        }

        PEACH_HD PEACH_FORCEINLINE friend constexpr Symmetric3 operator*(const Symmetric3& a, T k) {
            return Symmetric3{a.xx * k, a.yy * k, a.zz * k, a.xy * k, a.xz * k, a.yz * k};
        }

    private:

        template <typename>
        friend struct Symmetric6;

        using MemberPtr = T Symmetric3::*;

        PEACH_HD PEACH_FORCEINLINE static MemberPtr member(int i, int j) {
            constexpr MemberPtr MEMBER[3][3] = {
                {&Symmetric3::xx, &Symmetric3::xy, &Symmetric3::xz},
                {&Symmetric3::xy, &Symmetric3::yy, &Symmetric3::yz},
                {&Symmetric3::xz, &Symmetric3::yz, &Symmetric3::zz}
            };

            return MEMBER[i][j];
        }
    };


    using Ldl3f = Ldl3<float>;
    using Ldl3d = Ldl3<double>;
    using Symmetric3f = Symmetric3<float>;
    using Symmetric3d = Symmetric3<double>;

} // namespace peach::math
