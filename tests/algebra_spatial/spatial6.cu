
#include <gtest/gtest.h>

#include "peach_math/algebra_spatial/spatial6.hpp"
#include "support/compare.cuh"
#include "support/generator.cuh"


namespace {

template <typename T>
class Spatial6Test : public ::testing::Test {
};

using Scalars = ::testing::Types<float, double>;

} // namespace


TYPED_TEST_SUITE(Spatial6Test, Scalars);


TYPED_TEST(Spatial6Test, MotionArrayPutsTheAngularPartFirst)
{
    const peach::math::Motion6<TypeParam> m{{TypeParam{1}, TypeParam{2}, TypeParam{3}}, {TypeParam{4}, TypeParam{5}, TypeParam{6}}};
    TypeParam values[6];

    m.to_array(values);

    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(values[i], static_cast<TypeParam>(i + 1));
    }
}

TYPED_TEST(Spatial6Test, MotionCrossOfAMotionWithItselfIsZero)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(1);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Motion6<TypeParam> v = g.motion(TypeParam{2});

        support::expect_near(v.cross_motion(v), peach::math::Motion6<TypeParam>::zero(), t);
    }
}

TYPED_TEST(Spatial6Test, MotionCrossChangesSignWhenTheOperandsSwap)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(2);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Motion6<TypeParam> a = g.motion(TypeParam{2});
        const peach::math::Motion6<TypeParam> b = g.motion(TypeParam{2});

        support::expect_near(a.cross_motion(b), -b.cross_motion(a), t);
    }
}

TYPED_TEST(Spatial6Test, AForceAtThePointHasTheMomentAboutTheOrigin)
{
    support::Generator<TypeParam> g(4);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Vector3<TypeParam> p = g.vector3(TypeParam{1});
        const peach::math::Vector3<TypeParam> force = g.vector3(TypeParam{2});
        const peach::math::Force6<TypeParam> f = peach::math::Force6<TypeParam>::from_point_force(p, force);

        support::expect_near(f.angular, p.cross(force), 0.0);
        support::expect_near(f.linear, force, 0.0);
    }
}

TYPED_TEST(Spatial6Test, ForceCrossProductIsTheNegativeTransposeOfTheMotionCrossProduct)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(6);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Motion6<TypeParam> v = g.motion(TypeParam{2});
        const peach::math::Motion6<TypeParam> m = g.motion(TypeParam{2});
        const peach::math::Force6<TypeParam> f = g.force(TypeParam{2});

        EXPECT_TRUE(support::near(peach::math::power(m, peach::math::cross_force(v, f)), -peach::math::power(v.cross_motion(m), f), t));
    }
}

TYPED_TEST(Spatial6Test, ForceCrossProductOfAMotionDoesNoWorkOnItself)
{
    const double t = support::tol<TypeParam>(1e-4, 1e-12);
    support::Generator<TypeParam> g(7);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Motion6<TypeParam> v = g.motion(TypeParam{2});
        const peach::math::Force6<TypeParam> f = g.force(TypeParam{2});

        EXPECT_NEAR(peach::math::power(v, peach::math::cross_force(v, f)), 0.0, t);
    }
}
