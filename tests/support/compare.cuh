#pragma once

#include <gtest/gtest.h>

#include "peach_math/algebra.hpp"
#include "support/math.cuh"


namespace support {

    template <typename T>
    inline void expect_near(
        const peach::math::Vector3<T>& a,
        const peach::math::Vector3<T>& b,
        double tolerance
    )
    {
        EXPECT_TRUE(near(a.x, b.x, tolerance) && near(a.y, b.y, tolerance) && near(a.z, b.z, tolerance))
            << "(" << a.x << ", " << a.y << ", " << a.z << ") against (" << b.x << ", " << b.y << ", " << b.z << ")";
    }


    template <typename T>
    inline void expect_near(
        const peach::math::Matrix3<T>& a,
        const peach::math::Matrix3<T>& b,
        double tolerance
    )
    {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                EXPECT_TRUE(near(a.m[i][j], b.m[i][j], tolerance))
                    << "entry (" << i << ", " << j << "): " << a.m[i][j] << " against " << b.m[i][j];
            }
        }
    }


    template <typename T>
    inline void expect_near(
        const peach::math::Symmetric3<T>& a,
        const peach::math::Symmetric3<T>& b,
        double tolerance
    )
    {
        expect_near(a.to_matrix3(), b.to_matrix3(), tolerance);
    }


    template <typename T>
    inline void expect_near(
        const peach::math::Symmetric6<T>& a,
        const peach::math::Symmetric6<T>& b,
        double tolerance
    )
    {
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                EXPECT_TRUE(near(a.get(i, j), b.get(i, j), tolerance))
                    << "entry (" << i << ", " << j << "): " << a.get(i, j) << " against " << b.get(i, j);
            }
        }
    }


    template <typename Tag, typename T>
    inline void expect_near(
        const peach::math::Spatial6<Tag, T>& a,
        const peach::math::Spatial6<Tag, T>& b,
        double tolerance
    )
    {
        expect_near(a.angular, b.angular, tolerance);
        expect_near(a.linear, b.linear, tolerance);
    }


    template <typename T>
    inline void expect_symmetric(
        const T (&a)[6][6]
    )
    {
        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                EXPECT_EQ(a[i][j], a[j][i]) << "entry (" << i << ", " << j << ")";
            }
        }
    }

} // namespace support
