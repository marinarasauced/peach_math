#pragma once

#include <cstdint>
#include <random>

#include "peach_math/algebra.hpp"
#include "peach_math/quaternion.hpp"


namespace support {

    /// Number of random trials in a property test.
    inline constexpr int TRIALS = 200;


    /**
     * @brief Generates deterministic random values of scalar type `T` for the tests.
     */
    template <typename T>
    class Generator {

    public:

        explicit Generator(
            std::uint64_t seed
        ) : engine_(seed)
        {
        }


        T scalar(
            T scale
        )
        {
            return std::uniform_real_distribution<T>(-scale, scale)(engine_);
        }


        T positive(
            T low,
            T high
        )
        {
            return std::uniform_real_distribution<T>(low, high)(engine_);
        }


        peach::math::Vector3<T> vector3(
            T scale
        )
        {
            return {scalar(scale), scalar(scale), scalar(scale)};
        }


        peach::math::Matrix3<T> matrix3(
            T scale
        )
        {
            peach::math::Matrix3<T> a{};

            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    a.m[i][j] = scalar(scale);
                }
            }

            return a;
        }


        peach::math::Symmetric3<T> symmetric3(
            T scale
        )
        {
            return {scalar(scale), scalar(scale), scalar(scale), scalar(scale), scalar(scale), scalar(scale)};
        }


        /**
         * @brief Generates `B B^T + 0.5 I` for a random `B`.
         */
        peach::math::Symmetric3<T> positive_definite3(
        )
        {
            const peach::math::Matrix3<T> b = matrix3(T{1});
            const peach::math::Symmetric3<T> s = peach::math::Symmetric3<T>::from_matrix3(b.multiply_matrix3(b.transpose()));

            return s + peach::math::Symmetric3<T>{static_cast<T>(0.5), static_cast<T>(0.5), static_cast<T>(0.5), T{0}, T{0}, T{0}};
        }


        /**
         * @brief Generates `B B^T + 0.5 I` for a random six by six `B`.
         */
        peach::math::Symmetric6<T> positive_definite6(
        )
        {
            double b[6][6];

            for (int i = 0; i < 6; ++i) {
                for (int j = 0; j < 6; ++j) {
                    b[i][j] = scalar(T{1});
                }
            }

            peach::math::Symmetric6<T> s = peach::math::Symmetric6<T>::zero();

            for (int i = 0; i < 6; ++i) {
                for (int j = i; j < 6; ++j) {
                    double sum = i == j ? 0.5 : 0.0;

                    for (int k = 0; k < 6; ++k) {
                        sum += b[i][k] * b[j][k];
                    }

                    s.set(i, j, static_cast<T>(sum));
                }
            }

            return s;
        }


        peach::math::Quaternion<T> quaternion()
        {
            const T w = scalar(T{1});
            const T x = scalar(T{1});
            const T y = scalar(T{1});
            const T z = scalar(T{1});

            return peach::math::Quaternion<T>{w, x, y, z}.normalized();
        }


        peach::math::Matrix3<T> rotation()
        {
            return quaternion().to_matrix3();
        }


        peach::math::Transform<peach::math::Matrix3<T>> transform()
        {
            return {rotation(), vector3(static_cast<T>(0.5))};
        }


        template <typename S>
        S spatial(
            T scale
        )
        {
            return {vector3(scale), vector3(scale)};
        }

        peach::math::Motion6<T> motion(T scale) { return spatial<peach::math::Motion6<T>>(scale); }
        peach::math::Force6<T> force(T scale) { return spatial<peach::math::Force6<T>>(scale); }

    private:

        std::mt19937_64 engine_;
    };

} // namespace support
