
#include <gtest/gtest.h>

#include <vector>

#include "peach_math/rotation.hpp"
#include "support/compare.cuh"
#include "support/device.cuh"
#include "support/generator.cuh"


namespace {

constexpr int OUTPUTS = 27;


template <typename T>
struct Input {
    peach::math::Matrix3<T> rotation;
    peach::math::Vector3<T> vector;
    peach::math::Symmetric3<T> tensor;
    T angle;
};


template <typename T>
struct Evaluate {

    PEACH_HD void operator()(
        const Input<T>& in,
        T* out
    ) const
    {
        const peach::math::AxisRotation<peach::math::AxisX, T> rx = peach::math::AxisRotation<peach::math::AxisX, T>::from_angle(in.angle);
        const peach::math::AxisRotation<peach::math::AxisY, T> ry = peach::math::AxisRotation<peach::math::AxisY, T>::from_angle(in.angle);
        const peach::math::AxisRotation<peach::math::AxisZ, T> rz = peach::math::AxisRotation<peach::math::AxisZ, T>::from_angle(in.angle);
        const peach::math::Symmetric3<T> about_y = peach::math::symmetric_to_parent(ry, in.tensor);
        const peach::math::Symmetric3<T> general = peach::math::symmetric_to_parent(in.rotation, in.tensor);

        peach::math::to_child(rx, in.vector).to_array(out);
        peach::math::to_parent(rz, in.vector).to_array(out + 3);
        peach::math::to_child(in.rotation, in.vector).to_array(out + 6);
        peach::math::to_parent(in.rotation, in.vector).to_array(out + 9);
        peach::math::to_matrix3(ry).row(0).to_array(out + 12);

        out[15] = about_y.xx;
        out[16] = about_y.yy;
        out[17] = about_y.zz;
        out[18] = about_y.xy;
        out[19] = about_y.xz;
        out[20] = about_y.yz;
        out[21] = general.xx;
        out[22] = general.yy;
        out[23] = general.xy;
        out[24] = general.xz;
        out[25] = general.yz;
        out[26] = peach::math::AxisX::component(in.vector) + peach::math::AxisY::component(in.vector) + peach::math::AxisZ::component(in.vector);
    }
};


template <typename A, typename T>
struct AxisCase {
    using Axis = A;
    using Scalar = T;
};


template <typename C>
class AxisRotationTest : public ::testing::Test {
};


using AxisCases = ::testing::Types<
    AxisCase<peach::math::AxisX, float>,
    AxisCase<peach::math::AxisY, float>,
    AxisCase<peach::math::AxisZ, float>,
    AxisCase<peach::math::AxisX, double>,
    AxisCase<peach::math::AxisY, double>,
    AxisCase<peach::math::AxisZ, double>
>;


template <typename T>
class RotationTest : public ::testing::Test {
};


using Scalars = ::testing::Types<float, double>;

} // namespace


TYPED_TEST_SUITE(AxisRotationTest, AxisCases);
TYPED_TEST_SUITE(RotationTest, Scalars);


TYPED_TEST(RotationTest, TensorRotationKeepsTheTrace)
{
    const double t = support::tol<TypeParam>(1e-4, 1e-12);
    support::Generator<TypeParam> g(12);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> e = g.rotation();
        const peach::math::Symmetric3<TypeParam> s = g.symmetric3(TypeParam{2});

        EXPECT_NEAR(support::trace(peach::math::symmetric_to_parent(e, s)), support::trace(s), t);
    }
}

TYPED_TEST(RotationTest, ParentAndChildCoordinatesAreInverse)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(13);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> e = g.rotation();
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        support::expect_near(peach::math::to_parent(e, peach::math::to_child(e, v)), v, t);
    }
}

TYPED_TEST(RotationTest, TensorRotationActsAsTheRotatedProduct)
{
    const double t = support::tol<TypeParam>(1e-4, 1e-12);
    support::Generator<TypeParam> g(14);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> e = g.rotation();
        const peach::math::Symmetric3<TypeParam> s = g.symmetric3(TypeParam{2});
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        support::expect_near(peach::math::symmetric_to_parent(e, s).multiply_vector3(v), peach::math::to_parent(e, s.multiply_vector3(peach::math::to_child(e, v))), t);
    }
}

TYPED_TEST(AxisRotationTest, MatrixIsOrthonormalWithUnitDeterminant)
{
    using A = typename TypeParam::Axis;
    using S = typename TypeParam::Scalar;
    const double t = support::tol<S>(1e-5, 1e-13);
    support::Generator<S> g(15);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<S> e = peach::math::to_matrix3(peach::math::AxisRotation<A, S>::from_angle(g.scalar(S{3})));

        support::expect_near(e.multiply_matrix3(e.transpose()), peach::math::Matrix3<S>::identity(), t);
        EXPECT_NEAR(support::determinant(e), 1.0, t);
    }
}

TYPED_TEST(AxisRotationTest, ChildAndParentCoordinatesAreInverse)
{
    using A = typename TypeParam::Axis;
    using S = typename TypeParam::Scalar;
    const double t = support::tol<S>(1e-5, 1e-13);
    support::Generator<S> g(16);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const auto r = peach::math::AxisRotation<A, S>::from_angle(g.scalar(S{3}));
        const peach::math::Vector3<S> v = g.vector3(S{2});

        support::expect_near(peach::math::to_parent(r, peach::math::to_child(r, v)), v, t);
    }
}

TYPED_TEST(AxisRotationTest, VectorsAlongTheAxisAreUnchanged)
{
    using A = typename TypeParam::Axis;
    using S = typename TypeParam::Scalar;
    const double t = support::tol<S>(1e-6, 1e-14);
    support::Generator<S> g(17);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const auto r = peach::math::AxisRotation<A, S>::from_angle(g.scalar(S{3}));
        const peach::math::Vector3<S> axis = A::template unit<S>();

        support::expect_near(peach::math::to_child(r, axis), axis, t);
    }
}

TYPED_TEST(AxisRotationTest, ActsAsTheGeneralMatrix)
{
    using A = typename TypeParam::Axis;
    using S = typename TypeParam::Scalar;
    const double t_vec = support::tol<S>(1e-5, 1e-13);
    const double t_sym = support::tol<S>(1e-4, 1e-12);
    support::Generator<S> g(18);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const auto r = peach::math::AxisRotation<A, S>::from_angle(g.scalar(S{3}));
        const peach::math::Matrix3<S> e = peach::math::to_matrix3(r);
        const peach::math::Vector3<S> v = g.vector3(S{2});
        const peach::math::Symmetric3<S> s = g.symmetric3(S{2});

        support::expect_near(peach::math::to_child(r, v), peach::math::to_child(e, v), t_vec);
        support::expect_near(peach::math::to_parent(r, v), peach::math::to_parent(e, v), t_vec);
        support::expect_near(peach::math::symmetric_to_parent(r, s), peach::math::symmetric_to_parent(e, s), t_sym);
    }
}

TYPED_TEST(AxisRotationTest, AngleOfZeroIsTheIdentity)
{
    using A = typename TypeParam::Axis;
    using S = typename TypeParam::Scalar;
    support::Generator<S> g(19);
    const auto r = peach::math::AxisRotation<A, S>::from_angle(S{0});
    const peach::math::Vector3<S> v = g.vector3(S{2});

    support::expect_near(peach::math::to_child(r, v), v, 0.0);
}

TYPED_TEST(AxisRotationTest, AxisHelpersAreConsistentWithTheVectorOperations)
{
    using A = typename TypeParam::Axis;
    using S = typename TypeParam::Scalar;
    const double t = support::tol<S>(1e-6, 1e-14);
    support::Generator<S> g(20);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Vector3<S> a = g.vector3(S{2});
        const peach::math::Symmetric3<S> s = g.symmetric3(S{2});
        const peach::math::Vector3<S> axis = A::template unit<S>();

        EXPECT_EQ(axis[A::INDEX], S{1});
        EXPECT_EQ(A::component(axis), S{1});
        EXPECT_EQ(A::component(a), a.dot(axis));
        support::expect_near(A::cross_axis(a), a.cross(axis), t);
        support::expect_near(A::symmetric_column(s), s.multiply_vector3(axis), t);
        support::expect_near(A::add_component(a, S{2}), a + axis * S{2}, t);
    }
}

TEST(RotationDouble, So3ExponentialAndLogarithmRoundTrip)
{
    const double t_mat = 1e-12;
    const double t_vec = 1e-7;
    const peach::math::Vector3d vectors[] = {
        {0.0, 0.0, 0.0},
        {(1.0e-8), (-2.0e-8), (3.0e-8)},
        {(0.3), (-0.5), (0.7)},
        {(1.2), (0.4), (-0.9)},
        {0.0, 0.0, (3.1415)}
    };

    for (const auto& phi : vectors) {
        const peach::math::Matrix3d r = peach::math::rotation_from_vector(phi);
        const peach::math::Vector3d recovered = peach::math::rotation_to_vector(r);

        support::expect_near(r * r.transpose(), peach::math::Matrix3d::identity(), t_mat);
        support::expect_near(recovered, phi, t_vec);
    }
}

TYPED_TEST(RotationTest, SkewMatrixMatchesMatrix3Skew)
{
    const peach::math::Vector3<TypeParam> v{static_cast<TypeParam>(0.4), static_cast<TypeParam>(-0.7), static_cast<TypeParam>(0.25)};

    support::expect_near(peach::math::skew_matrix<peach::math::Matrix3<TypeParam>>(v), peach::math::Matrix3<TypeParam>::skew(v), 0.0);
}

TEST(RotationDouble, FirstAndSecondIntegralsMatchNumericalIntegralsAndIdentities)
{
    const peach::math::Vector3d phi1{0.4, -0.7, 0.25};
    const peach::math::Matrix3d g1 = peach::math::rotation_first_integral(phi1);
    peach::math::Matrix3d int1 = peach::math::Matrix3d::zero();
    constexpr int STEPS = 4000;
    for (int i = 0; i < STEPS; ++i) {
        const double s = (static_cast<double>(i) + 0.5) / static_cast<double>(STEPS);
        int1 += peach::math::rotation_from_vector(phi1 * s) * (1.0 / static_cast<double>(STEPS));
    }
    support::expect_near(g1, int1, 1.0e-7);

    const peach::math::Vector3d phi2{-0.3, 0.5, 0.6};
    const peach::math::Matrix3d g2 = peach::math::rotation_second_integral(phi2);
    peach::math::Matrix3d int2 = peach::math::Matrix3d::zero();
    for (int i = 0; i < STEPS; ++i) {
        const double s = (static_cast<double>(i) + 0.5) / static_cast<double>(STEPS);
        int2 += peach::math::rotation_from_vector(phi2 * s) * ((1.0 - s) / static_cast<double>(STEPS));
    }
    support::expect_near(g2, int2, 1.0e-7);

    const peach::math::Vector3d small[] = {
        {1.0e-4, -2.0e-4, 1.5e-4},
        {1.0e-3, -0.5e-3, 0.8e-3},
        {0.05, -0.04, 0.03}
    };
    for (const auto& phi : small) {
        const peach::math::Matrix3d k = peach::math::skew_matrix<peach::math::Matrix3d>(phi);
        const peach::math::Matrix3d m0 = peach::math::rotation_from_vector(phi);
        const peach::math::Matrix3d m1 = peach::math::rotation_first_integral(phi);
        const peach::math::Matrix3d m2 = peach::math::rotation_second_integral(phi);

        support::expect_near(k * m1, m0 - peach::math::Matrix3d::identity(), 1.0e-12);
        support::expect_near(k * m2, m1 - peach::math::Matrix3d::identity(), 1.0e-12);
    }
}

TYPED_TEST(RotationTest, DeviceResultsMatchTheHost)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-12);
    support::Generator<TypeParam> g(1);
    std::vector<Input<TypeParam>> inputs;

    for (int i = 0; i < support::SAMPLES; ++i) {
        inputs.push_back(Input<TypeParam>{g.rotation(), g.vector3(TypeParam{2}), g.symmetric3(TypeParam{2}), g.scalar(TypeParam{3})});
    }

    support::expect_device_matches_host<Evaluate<TypeParam>, Input<TypeParam>, TypeParam>(inputs, OUTPUTS, t);
}
