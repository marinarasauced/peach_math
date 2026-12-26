
#include <gtest/gtest.h>

#include "peach_math/algebra_linear/vector3.hpp"
#include "support/compare.cuh"
#include "support/generator.cuh"


namespace {

template <typename T>
class Vector3Test : public ::testing::Test {
};

using Scalars = ::testing::Types<float, double>;

} // namespace


TYPED_TEST_SUITE(Vector3Test, Scalars);


TYPED_TEST(Vector3Test, CrossIsOrthogonalToBothOperands)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(1);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Vector3<TypeParam> a = g.vector3(TypeParam{2});
        const peach::math::Vector3<TypeParam> b = g.vector3(TypeParam{2});
        const peach::math::Vector3<TypeParam> c = a.cross(b);

        EXPECT_NEAR(c.dot(a), 0.0, t);
        EXPECT_NEAR(c.dot(b), 0.0, t);
    }
}

TYPED_TEST(Vector3Test, CrossChangesSignWhenTheOperandsSwap)
{
    const double t = support::tol<TypeParam>(1e-6, 1e-14);
    support::Generator<TypeParam> g(2);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Vector3<TypeParam> a = g.vector3(TypeParam{2});
        const peach::math::Vector3<TypeParam> b = g.vector3(TypeParam{2});

        support::expect_near(a.cross(b), -b.cross(a), t);
    }
}

TYPED_TEST(Vector3Test, CrossOfAVectorWithItselfIsZero)
{
    support::Generator<TypeParam> g(3);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Vector3<TypeParam> a = g.vector3(TypeParam{2});

        support::expect_near(a.cross(a), peach::math::Vector3<TypeParam>::zero(), 0.0);
    }
}

TYPED_TEST(Vector3Test, NormSquaredIsTheDotProductWithItself)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(4);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Vector3<TypeParam> a = g.vector3(TypeParam{2});

        EXPECT_EQ(a.norm_squared(), a.dot(a));
        EXPECT_NEAR(a.norm() * a.norm(), a.norm_squared(), t);
    }
}

TYPED_TEST(Vector3Test, IndexOperatorReadsTheComponents)
{
    const peach::math::Vector3<TypeParam> a{TypeParam{1}, TypeParam{-2}, TypeParam{3}};

    EXPECT_EQ(a[0], a.x);
    EXPECT_EQ(a[1], a.y);
    EXPECT_EQ(a[2], a.z);
}
