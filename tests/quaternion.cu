
#include <gtest/gtest.h>

#include <cfloat>
#include <cmath>
#include <vector>

#include "peach_math/quaternion.hpp"
#include "peach_math/rotation.hpp"
#include "support/compare.cuh"
#include "support/device.cuh"
#include "support/generator.cuh"


namespace {

constexpr int OUTPUTS = 23;


template <typename T>
struct Input {
    peach::math::Quaternion<T> orientation;
    peach::math::Vector3<T> vector;
    peach::math::Vector3<T> omega;
};


template <typename T>
struct Evaluate {

    PEACH_HD void operator()(
        const Input<T>& in,
        T* out
    ) const
    {
        const peach::math::Quaternion<T> next = in.orientation.integrate(in.omega, static_cast<T>(0.01));
        const peach::math::Quaternion<T> exponential = peach::math::Quaternion<T>::from_rotation_vector(in.omega);
        const peach::math::Matrix3<T> matrix = in.orientation.to_matrix3();

        in.orientation.to_world(in.vector).to_array(out);
        in.orientation.to_body(in.vector).to_array(out + 3);

        out[6] = next.w;
        out[7] = next.x;
        out[8] = next.y;
        out[9] = next.z;
        out[10] = exponential.w;
        out[11] = exponential.x;
        out[12] = exponential.y;
        out[13] = exponential.z;

        matrix.row(0).to_array(out + 14);
        matrix.row(1).to_array(out + 17);

        out[20] = (in.orientation * exponential).w;
        out[21] = (in.orientation * exponential).y;
        out[22] = in.orientation.conjugate().z;
    }
};


template <typename T>
class QuaternionTest : public ::testing::Test {
};

using Scalars = ::testing::Types<float, double>;

} // namespace


TYPED_TEST_SUITE(QuaternionTest, Scalars);


TYPED_TEST(QuaternionTest, ScalarAndVectorAreTheComponents)
{
    const peach::math::Quaternion<TypeParam> q{static_cast<TypeParam>(0.5), TypeParam{-1}, TypeParam{2}, TypeParam{3}};

    EXPECT_EQ(q.scalar(), static_cast<TypeParam>(0.5));
    support::expect_near(q.vector3(), peach::math::Vector3<TypeParam>{TypeParam{-1}, TypeParam{2}, TypeParam{3}}, 0.0);
}

TYPED_TEST(QuaternionTest, NormalizedHasUnitNorm)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(1);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Quaternion<TypeParam> q = peach::math::Quaternion<TypeParam>{g.scalar(TypeParam{2}) + TypeParam{3}, g.scalar(TypeParam{2}), g.scalar(TypeParam{2}), g.scalar(TypeParam{2})}.normalized();

        EXPECT_NEAR(q.w * q.w + q.vector3().norm_squared(), 1.0, t);
    }
}

TYPED_TEST(QuaternionTest, ConjugateIsTheInverse)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(2);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Quaternion<TypeParam> q = g.quaternion();
        const peach::math::Quaternion<TypeParam> p = q * q.conjugate();

        EXPECT_NEAR(p.w, 1.0, t);
        EXPECT_NEAR(p.vector3().norm(), 0.0, t);
    }
}

TYPED_TEST(QuaternionTest, IdentityLeavesAVectorUnchanged)
{
    support::Generator<TypeParam> g(3);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        support::expect_near(peach::math::Quaternion<TypeParam>::identity().to_world(v), v, 0.0);
    }
}

TYPED_TEST(QuaternionTest, WorldAndBodyCoordinatesAreInverse)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(4);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Quaternion<TypeParam> q = g.quaternion();
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        support::expect_near(q.to_body(q.to_world(v)), v, t);
    }
}

TYPED_TEST(QuaternionTest, RotationKeepsTheLengthOfAVector)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(5);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Quaternion<TypeParam> q = g.quaternion();
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        EXPECT_NEAR(q.to_world(v).norm(), v.norm(), t);
    }
}

TYPED_TEST(QuaternionTest, RotationMatrixIsOrthonormalWithUnitDeterminant)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(6);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Matrix3<TypeParam> r = g.quaternion().to_matrix3();

        support::expect_near(r.multiply_matrix3(r.transpose()), peach::math::Matrix3<TypeParam>::identity(), t);
        EXPECT_NEAR(support::determinant(r), 1.0, t);
    }
}

TYPED_TEST(QuaternionTest, RotationMatrixActsAsTheRotationOfVectors)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(7);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Quaternion<TypeParam> q = g.quaternion();
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        support::expect_near(q.to_matrix3().multiply_vector3(v), q.to_world(v), t);
    }
}

TYPED_TEST(QuaternionTest, FromRotationRoundTripsThroughMatrix)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    const peach::math::Matrix3d rd = peach::math::rotation_from_euler_zyx(0.35, -0.42, 1.15);
    peach::math::Matrix3<TypeParam> r{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            r.m[i][j] = static_cast<TypeParam>(rd.m[i][j]);
        }
    }

    const peach::math::Quaternion<TypeParam> q = peach::math::Quaternion<TypeParam>::from_rotation(r);
    const peach::math::Matrix3<TypeParam> r2 = q.to_matrix3();

    support::expect_near(r, r2, t);
}

TYPED_TEST(QuaternionTest, ProductComposesRotations)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(8);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Quaternion<TypeParam> a = g.quaternion();
        const peach::math::Quaternion<TypeParam> b = g.quaternion();
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        support::expect_near((a * b).to_world(v), a.to_world(b.to_world(v)), t);
    }
}

TYPED_TEST(QuaternionTest, RotationVectorGivesAUnitQuaternionThatKeepsItsAxis)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(9);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Vector3<TypeParam> phi = g.vector3(TypeParam{2});
        const peach::math::Quaternion<TypeParam> q = peach::math::Quaternion<TypeParam>::from_rotation_vector(phi);

        EXPECT_NEAR(q.w * q.w + q.vector3().norm_squared(), 1.0, t);
        support::expect_near(q.to_world(phi), phi, t);
    }
}

TYPED_TEST(QuaternionTest, RotationVectorRotatesByItsNorm)
{
    const double t = support::tol<TypeParam>(1e-6, 1e-14);
    const TypeParam angle = static_cast<TypeParam>(0.7);
    const peach::math::Quaternion<TypeParam> q = peach::math::Quaternion<TypeParam>::from_rotation_vector({TypeParam{0}, TypeParam{0}, angle});
    const peach::math::Vector3<TypeParam> v = q.to_world({TypeParam{1}, TypeParam{0}, TypeParam{0}});

    EXPECT_NEAR(v.x, std::cos(angle), t);
    EXPECT_NEAR(v.y, std::sin(angle), t);
    EXPECT_NEAR(v.z, 0.0, t);
}

TYPED_TEST(QuaternionTest, RotationVectorOfZeroIsTheIdentity)
{
    const peach::math::Quaternion<TypeParam> q = peach::math::Quaternion<TypeParam>::from_rotation_vector(peach::math::Vector3<TypeParam>::zero());

    EXPECT_EQ(q.w, TypeParam{1});
    support::expect_near(q.vector3(), peach::math::Vector3<TypeParam>::zero(), 0.0);
}

TYPED_TEST(QuaternionTest, RotationVectorIsAccurateOnBothSidesOfTheSmallAngleThreshold)
{
    const double t = support::tol<TypeParam>(1e-7, 1e-14);
    const TypeParam eps = std::is_same_v<TypeParam, float> ? static_cast<TypeParam>(FLT_EPSILON) : static_cast<TypeParam>(DBL_EPSILON);
    const TypeParam threshold = std::sqrt(std::sqrt(eps));

    for (const TypeParam angle : {threshold * static_cast<TypeParam>(0.5), threshold * static_cast<TypeParam>(0.999), threshold * static_cast<TypeParam>(1.001), threshold * TypeParam{2}}) {
        const peach::math::Quaternion<TypeParam> q = peach::math::Quaternion<TypeParam>::from_rotation_vector({angle, TypeParam{0}, TypeParam{0}});

        EXPECT_NEAR(q.w, std::cos(0.5 * static_cast<double>(angle)), t) << "angle " << angle;
        EXPECT_NEAR(q.x, std::sin(0.5 * static_cast<double>(angle)), t) << "angle " << angle;
    }
}

TYPED_TEST(QuaternionTest, IntegrationWithZeroRateKeepsTheOrientation)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(10);

    for (int trial = 0; trial < support::TRIALS; ++trial) {
        const peach::math::Quaternion<TypeParam> q = g.quaternion();
        const peach::math::Quaternion<TypeParam> next = q.integrate(peach::math::Vector3<TypeParam>::zero(), static_cast<TypeParam>(0.01));
        const peach::math::Vector3<TypeParam> v = g.vector3(TypeParam{2});

        support::expect_near(next.to_world(v), q.to_world(v), t);
    }
}

TYPED_TEST(QuaternionTest, IntegrationKeepsAUnitQuaternion)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-13);
    support::Generator<TypeParam> g(11);
    peach::math::Quaternion<TypeParam> q = g.quaternion();

    for (int step = 0; step < 1000; ++step) {
        q = q.integrate(g.vector3(TypeParam{3}), static_cast<TypeParam>(0.01));
    }

    EXPECT_NEAR(q.w * q.w + q.vector3().norm_squared(), 1.0, t);
}

TYPED_TEST(QuaternionTest, IntegrationAboutOneAxisAddsTheAngle)
{
    const double t = support::tol<TypeParam>(1e-4, 1e-12);
    peach::math::Quaternion<TypeParam> q = peach::math::Quaternion<TypeParam>::identity();

    for (int step = 0; step < 100; ++step) {
        q = q.integrate({TypeParam{0}, TypeParam{0}, static_cast<TypeParam>(0.5)}, static_cast<TypeParam>(0.01));
    }

    const peach::math::Vector3<TypeParam> v = q.to_world({TypeParam{1}, TypeParam{0}, TypeParam{0}});

    EXPECT_NEAR(v.x, std::cos(0.5), t);
    EXPECT_NEAR(v.y, std::sin(0.5), t);
}

TYPED_TEST(QuaternionTest, DeviceResultsMatchTheHost)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-12);
    support::Generator<TypeParam> g(12);
    std::vector<Input<TypeParam>> inputs;

    for (int i = 0; i < support::SAMPLES; ++i) {
        inputs.push_back(Input<TypeParam>{g.quaternion(), g.vector3(TypeParam{2}), g.vector3(TypeParam{3})});
    }

    support::expect_device_matches_host<Evaluate<TypeParam>, Input<TypeParam>, TypeParam>(inputs, OUTPUTS, t);
}
