
#include <gtest/gtest.h>

#include <vector>

#include "peach_math/algebra.hpp"
#include "support/compare.cuh"
#include "support/device.cuh"
#include "support/generator.cuh"


namespace {

constexpr int OUTPUTS = 26;


template <typename T>
struct Input {
    peach::math::Vector3<T> vector;
    peach::math::Matrix3<T> matrix;
    peach::math::Symmetric3<T> symmetric;
    peach::math::Symmetric6<T> symmetric6;
    T rhs[6];
};


template <typename T>
struct Evaluate {

    PEACH_HD void operator()(
        const Input<T>& in,
        T* out
    ) const
    {
        const peach::math::Vector3<T> cross = in.vector.cross(in.matrix.multiply_vector3(in.vector));
        const peach::math::Vector3<T> product = in.matrix.multiply_matrix3(in.matrix.transpose()).multiply_vector3_transpose(in.vector);
        const peach::math::Vector3<T> solved = in.symmetric.ldlt().solve(in.vector);
        T solved6[6];

        in.symmetric6.ldlt().solve_array(in.rhs, solved6);

        cross.to_array(out);
        product.to_array(out + 3);
        solved.to_array(out + 6);
        out[9] = in.vector.norm();

        for (int i = 0; i < 6; ++i) {
            out[10 + i] = solved6[i];
        }

        peach::math::Symmetric6<T> updated = in.symmetric6;
        updated.subtract_scaled_outer(static_cast<T>(0.5), in.vector, cross);

        for (int i = 0; i < 6; ++i) {
            out[16 + i] = updated.get(i, i);
        }

        in.symmetric.to_matrix3().multiply_vector3(in.vector).to_array(out + 22);
        out[25] = in.symmetric.get(0, 2);
    }
};


template <typename S>
struct SymmetricTraits;


template <typename T>
struct SymmetricTraits<peach::math::Symmetric3<T>> {

    using Scalar = T;
    static constexpr int N = 3;

    static peach::math::Symmetric3<T> positive_definite(support::Generator<T>& g) { return g.positive_definite3(); }
    static T pivot(const peach::math::Ldl3<T>& f, int i) { return f.pivots[i]; }
    static T inverse_pivot(const peach::math::Ldl3<T>& f, int i) { return f.inverse_pivots[i]; }
};


template <typename T>
struct SymmetricTraits<peach::math::Symmetric6<T>> {

    using Scalar = T;
    static constexpr int N = 6;

    static peach::math::Symmetric6<T> positive_definite(support::Generator<T>& g) { return g.positive_definite6(); }
    static T pivot(const peach::math::Ldl6<T>& f, int i) { return f.pivot(i); }
    static T inverse_pivot(const peach::math::Ldl6<T>& f, int i) { return i < 3 ? f.angular.inverse_pivots[i] : f.schur.inverse_pivots[i - 3]; }
};


template <typename S>
class SymmetricMatrix : public ::testing::Test {
};


using SymmetricTypes = ::testing::Types<
    peach::math::Symmetric3f,
    peach::math::Symmetric3d,
    peach::math::Symmetric6f,
    peach::math::Symmetric6d
>;


template <typename T>
class LinearDevice : public ::testing::Test {
};


using Scalars = ::testing::Types<float, double>;

} // namespace


TYPED_TEST_SUITE(SymmetricMatrix, SymmetricTypes);
TYPED_TEST_SUITE(LinearDevice, Scalars);


TYPED_TEST(SymmetricMatrix, EntriesSetAndGetSymmetrically)
{
    using S = typename SymmetricTraits<TypeParam>::Scalar;
    TypeParam s = TypeParam::zero();

    for (int i = 0; i < SymmetricTraits<TypeParam>::N; ++i) {
        for (int j = 0; j < SymmetricTraits<TypeParam>::N; ++j) {
            const S v = static_cast<S>(10 * i + j);
            s.set(i, j, v);

            EXPECT_EQ(s.get(i, j), v);
            EXPECT_EQ(s.get(j, i), v);
        }
    }
}

TYPED_TEST(SymmetricMatrix, FactorizationOfAPositiveDefiniteMatrixHasPositivePivots)
{
    using S = typename SymmetricTraits<TypeParam>::Scalar;
    const double t = support::tol<S>(1e-5, 1e-13);
    support::Generator<S> g(2);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const auto f = SymmetricTraits<TypeParam>::positive_definite(g).ldlt();

        for (int i = 0; i < SymmetricTraits<TypeParam>::N; ++i) {
            EXPECT_GT(SymmetricTraits<TypeParam>::pivot(f, i), S{0});
            EXPECT_NEAR(SymmetricTraits<TypeParam>::pivot(f, i) * SymmetricTraits<TypeParam>::inverse_pivot(f, i), 1.0, t);
        }
    }
}


TYPED_TEST(LinearDevice, DeviceResultsMatchTheHost)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-12);
    support::Generator<TypeParam> g(1);
    std::vector<Input<TypeParam>> inputs;

    for (int i = 0; i < support::SAMPLES; ++i) {
        Input<TypeParam> in{g.vector3(TypeParam{2}), g.matrix3(TypeParam{2}), g.positive_definite3(), g.positive_definite6(), {}};

        for (TypeParam& e : in.rhs) {
            e = g.scalar(TypeParam{2});
        }

        inputs.push_back(in);
    }

    support::expect_device_matches_host<Evaluate<TypeParam>, Input<TypeParam>, TypeParam>(inputs, OUTPUTS, t);
}
