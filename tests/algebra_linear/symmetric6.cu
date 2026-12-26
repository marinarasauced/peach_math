
#include <gtest/gtest.h>

#include "peach_math/algebra_linear/symmetric6.hpp"
#include "support/compare.cuh"
#include "support/generator.cuh"


namespace {

template <typename T>
class Symmetric6Test : public ::testing::Test {
};

using Scalars = ::testing::Types<float, double>;

} // namespace


TYPED_TEST_SUITE(Symmetric6Test, Scalars);


TYPED_TEST(Symmetric6Test, DenseMatrixIsSymmetricAndHoldsTheEntries)
{
    support::Generator<TypeParam> g(21);

    const peach::math::Symmetric6<TypeParam> s = g.positive_definite6();
    TypeParam dense[6][6];

    s.to_dense(dense);
    support::expect_symmetric(dense);

    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            EXPECT_EQ(dense[i][j], s.get(i, j));
        }
    }
}

TYPED_TEST(Symmetric6Test, FactorizationSolvesTheSystem)
{
    const double t = support::tol<TypeParam>(1e-3, 1e-11);
    support::Generator<TypeParam> g(22);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Symmetric6<TypeParam> s = g.positive_definite6();
        TypeParam dense[6][6];
        TypeParam b[6];
        TypeParam x[6];
        TypeParam product[6];

        for (TypeParam& e : b) {
            e = g.scalar(TypeParam{2});
        }

        s.ldlt().solve_array(b, x);
        s.to_dense(dense);
        support::multiply_dense(dense, x, product);

        for (int i = 0; i < 6; ++i) {
            EXPECT_TRUE(support::near(product[i], b[i], t)) << "row " << i;
        }
    }
}

TYPED_TEST(Symmetric6Test, SubtractingAnOuterProductChangesEveryEntryByTheProduct)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(24);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Symmetric6<TypeParam> before = g.positive_definite6();
        const peach::math::Vector3<TypeParam> a = g.vector3(TypeParam{1});
        const peach::math::Vector3<TypeParam> b = g.vector3(TypeParam{1});
        const TypeParam k = g.positive(static_cast<TypeParam>(0.1), TypeParam{2});
        const TypeParam gg[6] = {a.x, a.y, a.z, b.x, b.y, b.z};
        peach::math::Symmetric6<TypeParam> after = before;

        after.subtract_scaled_outer(k, a, b);

        for (int i = 0; i < 6; ++i) {
            for (int j = 0; j < 6; ++j) {
                EXPECT_NEAR(after.get(i, j), before.get(i, j) - k * gg[i] * gg[j], t) << "entry (" << i << ", " << j << ")";
            }
        }
    }
}
