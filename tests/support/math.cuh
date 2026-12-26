#pragma once

#include <cmath>
#include <type_traits>

#include "peach_math/math.hpp"


namespace support {

    inline bool near(
        double a,
        double b,
        double tolerance
    )
    {
        return std::abs(a - b) <= tolerance * (1.0 + std::abs(a) + std::abs(b));
    }


    template <typename T>
    constexpr double tol(double f, double d)
    {
        return std::is_same_v<T, float> ? f : d;
    }


    template <typename T>
    inline double determinant(
        const peach::math::Matrix3<T>& a
    )
    {
        const auto& m = a.m;

        return static_cast<double>(m[0][0]) * (static_cast<double>(m[1][1]) * m[2][2] - static_cast<double>(m[1][2]) * m[2][1])
             - static_cast<double>(m[0][1]) * (static_cast<double>(m[1][0]) * m[2][2] - static_cast<double>(m[1][2]) * m[2][0])
             + static_cast<double>(m[0][2]) * (static_cast<double>(m[1][0]) * m[2][1] - static_cast<double>(m[1][1]) * m[2][0]);
    }


    template <typename T>
    inline double trace(
        const peach::math::Symmetric3<T>& s
    )
    {
        return static_cast<double>(s.xx) + s.yy + s.zz;
    }


    /**
     * @brief Writes the product of a dense six by six matrix and a vector.
     */
    template <typename T>
    inline void multiply_dense(
        const T (&a)[6][6],
        const T (&x)[6],
        T (&out)[6]
    )
    {
        for (int i = 0; i < 6; ++i) {
            double sum = 0.0;

            for (int j = 0; j < 6; ++j) {
                sum += static_cast<double>(a[i][j]) * static_cast<double>(x[j]);
            }

            out[i] = static_cast<T>(sum);
        }
    }


    template <typename R, typename T = typename R::Scalar>
    PEACH_HD PEACH_FORCEINLINE void to_dense(
        const peach::math::Transform<R>& x,
        T out[6][6]
    )
    {
        const peach::math::Matrix3<T> e = peach::math::to_matrix3(x.rotation);
        const peach::math::Matrix3<T> er = e.multiply_matrix3(peach::math::Matrix3<T>::skew(x.origin));

        PEACH_UNROLL
        for (int i = 0; i < 6; ++i) {

            PEACH_UNROLL
            for (int j = 0; j < 6; ++j) {
                out[i][j] = T{0};
            }
        }

        PEACH_UNROLL
        for (int i = 0; i < 3; ++i) {

            PEACH_UNROLL
            for (int j = 0; j < 3; ++j) {
                out[i][j] = e.m[i][j];
                out[3 + i][3 + j] = e.m[i][j];
                out[3 + i][j] = -er.m[i][j];
            }
        }
    }

} // namespace support
