
#include <gtest/gtest.h>

#include "peach_math/algebra_linear/symmetric3.hpp"
#include "support/compare.cuh"
#include "support/generator.cuh"


namespace {

template <typename T>
class Symmetric3Test : public ::testing::Test {
};

using Scalars = ::testing::Types<float, double>;

} // namespace


TYPED_TEST_SUITE(Symmetric3Test, Scalars);


TYPED_TEST(Symmetric3Test, ConversionToAMatrixIsSymmetric)
{
    support::Generator<TypeParam> g(13);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> a = g.symmetric3(TypeParam{2}).to_matrix3();

        support::expect_near(a, a.transpose(), 0.0);
    }
}

TYPED_TEST(Symmetric3Test, SymmetricPartOfAMatrixAveragesOppositeEntries)
{
    const double t = support::tol<TypeParam>(1e-6, 1e-14);
    support::Generator<TypeParam> g(14);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> a = g.matrix3(TypeParam{2});
        const peach::math::Symmetric3<TypeParam> s = peach::math::Symmetric3<TypeParam>::from_matrix3(a);

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                EXPECT_NEAR(s.get(i, j), static_cast<TypeParam>(0.5) * (a.m[i][j] + a.m[j][i]), t);
            }
        }
    }
}

TYPED_TEST(Symmetric3Test, SymmetricPartOfASymmetricMatrixIsTheMatrix)
{
    support::Generator<TypeParam> g(15);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Symmetric3<TypeParam> s = g.symmetric3(TypeParam{2});

        support::expect_near(peach::math::Symmetric3<TypeParam>::from_matrix3(s.to_matrix3()), s, 0.0);
    }
}

TYPED_TEST(Symmetric3Test, ProductWithAVectorEqualsTheMatrixProduct)
{
    const double t = support::tol<TypeParam>(1e-6, 1e-14);
    support::Generator<TypeParam> g(16);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Symmetric3<TypeParam> s = g.symmetric3(TypeParam{2});
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});
        TypeParam out[3];
        const TypeParam in[3] = {v.x, v.y, v.z};

        s.multiply_array(in, out);

        support::expect_near(s.multiply_vector3(v), s.to_matrix3().multiply_vector3(v), t);
        support::expect_near(peach::math::Vector3<TypeParam>::from_array(out), s.multiply_vector3(v), 0.0);
    }
}

TYPED_TEST(Symmetric3Test, FactorizationSolvesTheSystem)
{
    const double t = support::tol<TypeParam>(1e-4, 1e-12);
    support::Generator<TypeParam> g(17);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Symmetric3<TypeParam> s = g.positive_definite3();
        const peach::math::Vector3<TypeParam> b = g.vector3(TypeParam{2});
        const peach::math::Vector3<TypeParam> x = s.ldlt().solve(b);

        support::expect_near(s.multiply_vector3(x), b, t);
    }
}

TYPED_TEST(Symmetric3Test, FactorsMultiplyBackToTheMatrix)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-12);
    support::Generator<TypeParam> g(19);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Symmetric3<TypeParam> s = g.positive_definite3();
        const peach::math::Ldl3<TypeParam> f = s.ldlt();
        const peach::math::Matrix3<TypeParam> l{{{TypeParam{1}, TypeParam{0}, TypeParam{0}}, {f.l10, TypeParam{1}, TypeParam{0}}, {f.l20, f.l21, TypeParam{1}}}};
        const peach::math::Matrix3<TypeParam> d{{{f.pivots[0], TypeParam{0}, TypeParam{0}}, {TypeParam{0}, f.pivots[1], TypeParam{0}}, {TypeParam{0}, TypeParam{0}, f.pivots[2]}}};

        support::expect_near(l.multiply_matrix3(d).multiply_matrix3(l.transpose()), s.to_matrix3(), t);
    }
}
