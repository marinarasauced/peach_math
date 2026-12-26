
#include <gtest/gtest.h>

#include "peach_math/algebra.hpp"
#include "peach_math/quaternion.hpp"
#include "support/compare.cuh"
#include "support/generator.cuh"


namespace {

template <typename T>
T operand(support::Generator<typename T::Scalar>& g);

template <>
peach::math::Vector3f operand(support::Generator<float>& g) { return g.vector3(2.0f); }
template <>
peach::math::Vector3d operand(support::Generator<double>& g) { return g.vector3(2.0); }

template <>
peach::math::Matrix3f operand(support::Generator<float>& g) { return g.matrix3(2.0f); }
template <>
peach::math::Matrix3d operand(support::Generator<double>& g) { return g.matrix3(2.0); }

template <>
peach::math::Symmetric3f operand(support::Generator<float>& g) { return g.symmetric3(2.0f); }
template <>
peach::math::Symmetric3d operand(support::Generator<double>& g) { return g.symmetric3(2.0); }

template <>
peach::math::Symmetric6f operand(support::Generator<float>& g) { return g.positive_definite6(); }
template <>
peach::math::Symmetric6d operand(support::Generator<double>& g) { return g.positive_definite6(); }

template <>
peach::math::Motion6f operand(support::Generator<float>& g) { return g.motion(2.0f); }
template <>
peach::math::Motion6d operand(support::Generator<double>& g) { return g.motion(2.0); }

template <>
peach::math::Force6f operand(support::Generator<float>& g) { return g.force(2.0f); }
template <>
peach::math::Force6d operand(support::Generator<double>& g) { return g.force(2.0); }


template <typename T>
class Algebraic : public ::testing::Test {
};


using AlgebraicTypes = ::testing::Types<
    peach::math::Vector3f,
    peach::math::Vector3d,
    peach::math::Matrix3f,
    peach::math::Matrix3d,
    peach::math::Symmetric3f,
    peach::math::Symmetric3d,
    peach::math::Symmetric6f,
    peach::math::Symmetric6d,
    peach::math::Motion6f,
    peach::math::Motion6d,
    peach::math::Force6f,
    peach::math::Force6d
>;


template <typename T>
class ArrayConversion : public ::testing::Test {
};


using ArrayTypes = ::testing::Types<
    peach::math::Vector3f,
    peach::math::Vector3d,
    peach::math::Motion6f,
    peach::math::Motion6d,
    peach::math::Force6f,
    peach::math::Force6d
>;

} // namespace


static_assert(peach::math::Algebraic<peach::math::Vector3f> && peach::math::Algebraic<peach::math::Vector3d>);
static_assert(peach::math::Algebraic<peach::math::Matrix3f> && peach::math::Algebraic<peach::math::Matrix3d>);
static_assert(peach::math::Algebraic<peach::math::Symmetric3f> && peach::math::Algebraic<peach::math::Symmetric3d>);
static_assert(peach::math::Algebraic<peach::math::Symmetric6f> && peach::math::Algebraic<peach::math::Symmetric6d>);
static_assert(peach::math::Algebraic<peach::math::Motion6f> && peach::math::Algebraic<peach::math::Motion6d>);
static_assert(peach::math::Algebraic<peach::math::Force6f> && peach::math::Algebraic<peach::math::Force6d>);
static_assert(!peach::math::Algebraic<peach::math::Quaternionf> && !peach::math::Algebraic<peach::math::Quaterniond>);
static_assert(!peach::math::Algebraic<float> && !peach::math::Algebraic<double>);


TYPED_TEST_SUITE(Algebraic, AlgebraicTypes);
TYPED_TEST_SUITE(ArrayConversion, ArrayTypes);


TYPED_TEST(Algebraic, OperatorsAreConsistent)
{
    using S = typename TypeParam::Scalar;
    const double t = support::tol<S>(1e-6, 1e-14);
    support::Generator<S> g(1);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const TypeParam a = operand<TypeParam>(g);
        const TypeParam b = operand<TypeParam>(g);
        TypeParam c = a;

        support::expect_near((a + b) - b, a, t);
        support::expect_near(a * S{2}, a + a, t);
        support::expect_near(S{2} * a, a * S{2}, 0.0);
        support::expect_near(-a + a, TypeParam::zero(), 0.0);

        c += b;
        support::expect_near(c, a + b, 0.0);

        c -= b;
        support::expect_near(c, a, t);
    }
}

TYPED_TEST(ArrayConversion, ArrayRoundTripKeepsTheComponents)
{
    using S = typename TypeParam::Scalar;
    support::Generator<S> g(2);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const TypeParam a = operand<TypeParam>(g);
        S values[6];

        a.to_array(values);

        support::expect_near(TypeParam::from_array(values), a, 0.0);
    }
}
