// =================================================================================================
// transform.hpp
//
// Date : 2026-11-18
// Created by : Marina NELSON
//
// This file contains the Plucker coordinate transforms (`Transform`, `JointTransform`) between
// parent and child frames for six-dimensional spatial vectors (motion, forces, etc.).
//
// References :
// - Featherstone, Rigid Body Dynamics Algorithms (2008), Sec. 2.8.
//
// =================================================================================================

#pragma once

#include <concepts>

#include "peach_math/algebraic.hpp"
#include "peach_math/algebra_linear/matrix3.hpp"
#include "peach_math/algebra_linear/vector3.hpp"
#include "peach_math/algebra_spatial/spatial6.hpp"
#include "peach_math/qualifiers.hpp"
#include "peach_math/rotation.hpp"


namespace peach::math {

    /**
     * @brief Plucker transform X = rot(E) xlt(r) from a parent frame to a child frame.
     *
     * @details
     * The rotation `E` maps parent to child coordinates.
     * The origin `r` is the child origin in parent coordinates.
     * 
     * @tparam R Rotation type, `Matrix3<T>` or `AxisRotation<A, T>`.
     */
    template <typename R = Matrix3f>
    struct Transform {

        using Scalar = typename R::Scalar;

        R rotation;
        Vector3<Scalar> origin;


        PEACH_HD PEACH_FORCEINLINE static Transform identity() requires std::same_as<R, Matrix3<Scalar>> {
            return {Matrix3<Scalar>::identity(), Vector3<Scalar>::zero()};
        }


        PEACH_HD PEACH_FORCEINLINE Transform inverse() const requires std::same_as<R, Matrix3<Scalar>> {
            return {rotation.transpose(), -rotation.multiply_vector3(origin)};
        }

        template <typename S>
        PEACH_HD PEACH_FORCEINLINE Transform then(const Transform<S>& next) const requires (std::same_as<R, Matrix3<Scalar>> && std::same_as<typename S::Scalar, Scalar>) {
            return {to_matrix3(next.rotation).multiply_matrix3(rotation), origin + rotation.multiply_vector3_transpose(next.origin)};
        }


        PEACH_HD PEACH_FORCEINLINE Force6<Scalar> force_to_child(Force6<Scalar> f) const {
            return {to_child(rotation, f.angular - origin.cross(f.linear)), to_child(rotation, f.linear)};
        }

        PEACH_HD PEACH_FORCEINLINE Force6<Scalar> force_to_parent(Force6<Scalar> f) const {
            const Vector3<Scalar> linear = to_parent(rotation, f.linear);

            return {to_parent(rotation, f.angular) + origin.cross(linear), linear};
        }

        PEACH_HD PEACH_FORCEINLINE Motion6<Scalar> motion_to_child(Motion6<Scalar> m) const {
            return {to_child(rotation, m.angular), to_child(rotation, m.linear - origin.cross(m.angular))};
        }

        PEACH_HD PEACH_FORCEINLINE Motion6<Scalar> motion_to_parent(Motion6<Scalar> m) const {
            const Vector3<Scalar> angular = to_parent(rotation, m.angular);

            return {angular, to_parent(rotation, m.linear) + origin.cross(angular)};
        }


        PEACH_HD PEACH_FORCEINLINE Transform<Matrix3<Scalar>> with_matrix3_rotation() const { return {to_matrix3(rotation), origin}; }
    };


    using Transformf = Transform<Matrix3f>;
    using Transformd = Transform<Matrix3d>;


    template <typename A, typename T = float>
    using JointTransform = Transform<AxisRotation<A, T>>;

    template <typename A>
    using JointTransformf = JointTransform<A, float>;

    template <typename A>
    using JointTransformd = JointTransform<A, double>;

} // namespace peach::math
