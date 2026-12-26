
#include <gtest/gtest.h>

#include "peach_math/algebra_linear/matrix3.hpp"
#include "support/compare.cuh"
#include "support/generator.cuh"


namespace {

template <typename T>
class Matrix3Test : public ::testing::Test {
};

using Scalars = ::testing::Types<float, double>;

} // namespace


TYPED_TEST_SUITE(Matrix3Test, Scalars);


TYPED_TEST(Matrix3Test, TransposingTwiceGivesTheMatrix)
{
    support::Generator<TypeParam> g(6);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> a = g.matrix3(TypeParam{2});

        support::expect_near(a.transpose().transpose(), a, 0.0);
    }
}

TYPED_TEST(Matrix3Test, IdentityLeavesAVectorUnchanged)
{
    support::Generator<TypeParam> g(7);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        support::expect_near(peach::math::Matrix3<TypeParam>::identity().multiply_vector3(v), v, 0.0);
    }
}

TYPED_TEST(Matrix3Test, TransposedProductEqualsTheProductWithTheTranspose)
{
    const double t = support::tol<TypeParam>(1e-6, 1e-14);
    support::Generator<TypeParam> g(8);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> a = g.matrix3(TypeParam{2});
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        support::expect_near(a.multiply_vector3_transpose(v), a.transpose().multiply_vector3(v), t);
    }
}

TYPED_TEST(Matrix3Test, MatrixProductActsAsTheTwoProductsInSequence)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(9);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> a = g.matrix3(TypeParam{2});
        const peach::math::Matrix3<TypeParam> b = g.matrix3(TypeParam{2});
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        support::expect_near((a * b).multiply_vector3(v), a.multiply_vector3(b.multiply_vector3(v)), t);
        support::expect_near(a * b, a.multiply_matrix3(b), 0.0);
    }
}

TYPED_TEST(Matrix3Test, TransposeOfAProductIsTheReversedProductOfTransposes)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(10);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> a = g.matrix3(TypeParam{2});
        const peach::math::Matrix3<TypeParam> b = g.matrix3(TypeParam{2});

        support::expect_near(a.multiply_matrix3(b).transpose(), b.transpose().multiply_matrix3(a.transpose()), t);
    }
}

TYPED_TEST(Matrix3Test, SkewMatrixActsAsTheCrossProduct)
{
    const double t = support::tol<TypeParam>(1e-6, 1e-14);
    support::Generator<TypeParam> g(11);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Vector3<TypeParam> a = g.vector3(TypeParam{2});
        const peach::math::Vector3<TypeParam> b = g.vector3(TypeParam{2});

        support::expect_near(peach::math::Matrix3<TypeParam>::skew(a).multiply_vector3(b), a.cross(b), t);
    }
}

TYPED_TEST(Matrix3Test, SkewMatrixIsAntisymmetric)
{
    support::Generator<TypeParam> g(12);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> s = peach::math::Matrix3<TypeParam>::skew(g.vector3(TypeParam{2}));

        support::expect_near(s.transpose(), -s, 0.0);
    }
}

TYPED_TEST(Matrix3Test, RowColumnCallOperatorAndTraceReadAndWriteTheEntries)
{
    peach::math::Matrix3<TypeParam> a = peach::math::Matrix3<TypeParam>::zero();

    a(1, 2) = static_cast<TypeParam>(3.5);
    a(0, 0) = static_cast<TypeParam>(1.0);
    a(1, 1) = static_cast<TypeParam>(2.0);
    a(2, 2) = static_cast<TypeParam>(-0.5);

    EXPECT_EQ(a.row(1).z, static_cast<TypeParam>(3.5));
    EXPECT_EQ(a.row(2).y, TypeParam{0});
    EXPECT_EQ(a.column(2).y, static_cast<TypeParam>(3.5));
    EXPECT_EQ(a.column(1).z, TypeParam{0});
    EXPECT_EQ(a(1, 2), a.m[1][2]);
    EXPECT_EQ(a.trace(), static_cast<TypeParam>(2.5));
}
