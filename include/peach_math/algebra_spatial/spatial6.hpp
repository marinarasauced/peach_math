// =================================================================================================
// spatial6.hpp
//
// Date : 2026-11-18
// Created by : Marina NELSON
//
// This file contains type-generic spatial6 (angular, linear) structures using portable CUDA
// qualifiers. The tags define the type of the structure ; i.e., if it is for forces, motion, etc.
// The spatial6 struct is then implemented for a six-dimensional motions and forces.
//
// References :
// - Featherstone, Rigid Body Dynamics Algorithms (2008), Ch. 2.
//
// =================================================================================================

#pragma once

#include <concepts>

#include "peach_math/algebraic.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/qualifiers.hpp"


namespace peach::math {

    /// Tag of a spatial force vector.
    struct ForceTag {};

    /// Tag of a spatial motion vector.
    struct MotionTag {};


    /**
     * @brief Spatial vector [angular; linear].
     * 
     * @tparam Tag like `ForceTag`, `MotionTag`, etc.
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename Tag, typename T>
    struct Spatial6 {

        using Scalar = T;
        static constexpr bool ALGEBRAIC = true;

        Vector3<T> angular;
        Vector3<T> linear;

    
        PEACH_HD PEACH_FORCEINLINE static constexpr Spatial6 zero() {
            return {Vector3<T>::zero(), Vector3<T>::zero()};
        }


        PEACH_HD PEACH_FORCEINLINE static Spatial6 from_array(const T* a) {
            return {Vector3<T>::from_array(a), Vector3<T>::from_array(a + 3)};
        }

        PEACH_HD PEACH_FORCEINLINE void to_array(T* a) const {
            angular.to_array(a);
            linear.to_array(a + 3);
        }

        PEACH_HD PEACH_FORCEINLINE static Spatial6 from_point_force(Vector3<T> p, Vector3<T> force) requires std::same_as<Tag, ForceTag> {
            return {p.cross(force), force};
        }


        PEACH_HD PEACH_FORCEINLINE Spatial6 cross_motion(Spatial6 m) const requires std::same_as<Tag, MotionTag> {
            return {angular.cross(m.angular), angular.cross(m.linear) + linear.cross(m.angular)};
        }


        PEACH_HD PEACH_FORCEINLINE friend constexpr Spatial6 operator+(Spatial6 a, Spatial6 b) {
            return Spatial6{a.angular + b.angular, a.linear + b.linear};
        }

        PEACH_HD PEACH_FORCEINLINE friend constexpr Spatial6 operator*(Spatial6 a, T k) {
            return Spatial6{a.angular * k, a.linear * k};
        }
    };


    template <typename Tag>
    using Spatial6f = Spatial6<Tag, float>;

    template <typename Tag>
    using Spatial6d = Spatial6<Tag, double>;


    /**
     * @brief Spatial motion vector.
     *
     * @details
     * It is a velocity or an acceleration.
     * The linear part is the velocity of the point of the body at the frame origin.
     * 
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename T>
    using Motion6 = Spatial6<MotionTag, T>;

    using Motion6f = Motion6<float>;
    using Motion6d = Motion6<double>;


    /**
     * @brief Spatial force vector.
     * 
     * @details
     * The angular part is the applied torque.
     * The linear part is the applied force.
     * 
     * @tparam T Scalar type (`float` or `double`).
     */
    template <typename T>
    using Force6 = Spatial6<ForceTag, T>;

    using Force6f = Force6<float>;
    using Force6d = Force6<double>;

    template <typename T>
    PEACH_HD PEACH_FORCEINLINE Force6<T> cross_force(Motion6<T> v, Force6<T> f) {
        return {v.angular.cross(f.angular) + v.linear.cross(f.linear), v.angular.cross(f.linear)};
    }

    template <typename T>
    PEACH_HD PEACH_FORCEINLINE T power(Motion6<T> m, Force6<T> f) {
        return m.angular.dot(f.angular) + m.linear.dot(f.linear);
    }

} // namespace peach::math
