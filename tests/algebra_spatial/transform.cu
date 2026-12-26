
#include <gtest/gtest.h>

#include "peach_math/algebra_spatial/transform.hpp"
#include "support/compare.cuh"
#include "support/generator.cuh"


namespace {

template <typename T>
class TransformTest : public ::testing::Test {
};

using Scalars = ::testing::Types<float, double>;

} // namespace


TYPED_TEST_SUITE(TransformTest, Scalars);


TYPED_TEST(TransformTest, MotionToChildAndToParentAreInverse)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(8);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Transform<peach::math::Matrix3<TypeParam>> x = g.transform();
        const peach::math::Motion6<TypeParam> m = g.motion(TypeParam{2});

        support::expect_near(x.motion_to_parent(x.motion_to_child(m)), m, t);
    }
}

TYPED_TEST(TransformTest, ForceToChildAndToParentAreInverse)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(9);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Transform<peach::math::Matrix3<TypeParam>> x = g.transform();
        const peach::math::Force6<TypeParam> f = g.force(TypeParam{2});

        support::expect_near(x.force_to_parent(x.force_to_child(f)), f, t);
    }
}

TYPED_TEST(TransformTest, PowerDoesNotDependOnTheFrame)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(10);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Transform<peach::math::Matrix3<TypeParam>> x = g.transform();
        const peach::math::Motion6<TypeParam> m = g.motion(TypeParam{2});
        const peach::math::Force6<TypeParam> f = g.force(TypeParam{2});

        EXPECT_TRUE(support::near(peach::math::power(x.motion_to_child(m), x.force_to_child(f)), peach::math::power(m, f), t));
    }
}

TYPED_TEST(TransformTest, DenseMatrixActsAsTheMotionTransform)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(11);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Transform<peach::math::Matrix3<TypeParam>> x = g.transform();
        const peach::math::Motion6<TypeParam> m = g.motion(TypeParam{2});
        TypeParam dense[6][6];
        TypeParam in[6];
        TypeParam out[6];

        support::to_dense(x, dense);
        m.to_array(in);
        support::multiply_dense(dense, in, out);

        support::expect_near(peach::math::Motion6<TypeParam>::from_array(out), x.motion_to_child(m), t);
    }
}

TYPED_TEST(TransformTest, InverseMapsChildCoordinatesBackToParentCoordinates)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(12);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Transform<peach::math::Matrix3<TypeParam>> x = g.transform();
        const peach::math::Motion6<TypeParam> m = g.motion(TypeParam{2});

        support::expect_near(x.inverse().motion_to_child(x.motion_to_child(m)), m, t);
    }
}

TYPED_TEST(TransformTest, ComposingAppliesBothTransformsInOrder)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(13);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Transform<peach::math::Matrix3<TypeParam>> x = g.transform();
        const peach::math::Transform<peach::math::Matrix3<TypeParam>> next = g.transform();
        const peach::math::Motion6<TypeParam> m = g.motion(TypeParam{2});

        support::expect_near(x.then(next).motion_to_child(m), next.motion_to_child(x.motion_to_child(m)), t);
    }
}

TYPED_TEST(TransformTest, IdentityLeavesAMotionUnchanged)
{
    support::Generator<TypeParam> g(14);
    const peach::math::Motion6<TypeParam> m = g.motion(TypeParam{2});

    support::expect_near(peach::math::Transform<peach::math::Matrix3<TypeParam>>::identity().motion_to_child(m), m, 0.0);
}

TYPED_TEST(TransformTest, JointTransformActsAsItsGeneralMatrixForm)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(15);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::JointTransform<peach::math::AxisY, TypeParam> x{
            peach::math::AxisRotation<peach::math::AxisY, TypeParam>::from_angle(g.scalar(TypeParam{3})),
            g.vector3(static_cast<TypeParam>(0.5))
        };
        const peach::math::Transform<peach::math::Matrix3<TypeParam>> general = x.with_matrix3_rotation();
        const peach::math::Motion6<TypeParam> m = g.motion(TypeParam{2});
        const peach::math::Force6<TypeParam> f = g.force(TypeParam{2});

        support::expect_near(x.motion_to_child(m), general.motion_to_child(m), t);
        support::expect_near(x.force_to_parent(f), general.force_to_parent(f), t);
    }
}
