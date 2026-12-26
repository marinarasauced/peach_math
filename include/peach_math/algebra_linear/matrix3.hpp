// =================================================================================================
// matrix3.hpp
//
// Date : 2026-11-18
// Created by : Marina NELSON
//
// This file contains a type-generic Matrix3 structure using portable CUDA qualifiers.
//   
// =================================================================================================

#pragma once

#include <cstddef>

#include "peach_math/algebraic.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/qualifiers.hpp"


namespace peach::math {

    /**
     * @brief Matrix of three by three scalars in row-major order.
     * 
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename T>
    struct Matrix3 {

        using Scalar = T;
        static constexpr bool ALGEBRAIC = true;

        T m[3][3];


        PEACH_HD PEACH_FORCEINLINE static constexpr Matrix3 identity() {
            return {{{T{1}, T{0}, T{0}}, {T{0}, T{1}, T{0}}, {T{0}, T{0}, T{1}}}};
        }

        PEACH_HD PEACH_FORCEINLINE static constexpr Matrix3 zero() {
            return {{{T{0}, T{0}, T{0}}, {T{0}, T{0}, T{0}}, {T{0}, T{0}, T{0}}}};
        }

        PEACH_HD PEACH_FORCEINLINE static constexpr Matrix3 skew(Vector3<T> a) {
            return {{{T{0}, -a.z, a.y}, {a.z, T{0}, -a.x}, {-a.y, a.x, T{0}}}};
        }

        PEACH_HD PEACH_FORCEINLINE constexpr T operator()(std::size_t r, std::size_t c) const { return m[r][c]; }
        PEACH_HD PEACH_FORCEINLINE constexpr T& operator()(std::size_t r, std::size_t c) { return m[r][c]; }

        PEACH_HD PEACH_FORCEINLINE constexpr T trace() const { return m[0][0] + m[1][1] + m[2][2]; }


        PEACH_HD PEACH_FORCEINLINE Vector3<T> column(int j) const { return {m[0][j], m[1][j], m[2][j]}; }
        PEACH_HD PEACH_FORCEINLINE Vector3<T> row(int i) const { return {m[i][0], m[i][1], m[i][2]}; }


        PEACH_HD PEACH_FORCEINLINE Matrix3 multiply_matrix3(const Matrix3& b) const {
            return map([&](int i, int j) { return row(i).dot(b.column(j)); });
        }

        PEACH_HD PEACH_FORCEINLINE Vector3<T> multiply_vector3(Vector3<T> v) const {
            return {row(0).dot(v), row(1).dot(v), row(2).dot(v)};
        }

        PEACH_HD PEACH_FORCEINLINE Vector3<T> multiply_vector3_transpose(Vector3<T> v) const {
            return {column(0).dot(v), column(1).dot(v), column(2).dot(v)};
        }

        PEACH_HD PEACH_FORCEINLINE Matrix3 transpose() const {
            return map([&](int i, int j) { return m[j][i]; });
        }


        PEACH_HD PEACH_FORCEINLINE friend Matrix3 operator+(const Matrix3& a, const Matrix3& b) {
            return map([&](int i, int j) { return a.m[i][j] + b.m[i][j]; });
        }

        PEACH_HD PEACH_FORCEINLINE friend Matrix3 operator*(const Matrix3& a, T k) {
            return map([&](int i, int j) { return a.m[i][j] * k; });
        }

        PEACH_HD PEACH_FORCEINLINE friend Matrix3 operator*(const Matrix3& a, const Matrix3& b) {
            return a.multiply_matrix3(b);
        }

    private:

        template <typename F>
        PEACH_HD PEACH_FORCEINLINE static Matrix3 map(F f) {
            Matrix3 out{};

            PEACH_UNROLL
            for (int i = 0; i < 3; ++i) {

                PEACH_UNROLL
                for (int j = 0; j < 3; ++j) {
                    out.m[i][j] = f(i, j);
                }
            }

            return out;
        }
    };


    using Matrix3f = Matrix3<float>;
    using Matrix3d = Matrix3<double>;

} // namespace peach::math
