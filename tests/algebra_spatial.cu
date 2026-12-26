
#include <gtest/gtest.h>

#include <vector>

#include "peach_math/algebra.hpp"
#include "support/device.cuh"
#include "support/generator.cuh"
#include "support/math.cuh"


namespace {

constexpr int OUTPUTS = 26;


template <typename T>
struct Input {
    peach::math::Transform<peach::math::Matrix3<T>> transform;
    peach::math::Motion6<T> motion;
    peach::math::Force6<T> force;
    T angle;
};


template <typename T>
struct Evaluate {

    PEACH_HD void operator()(
        const Input<T>& in,
        T* out
    ) const
    {
        const peach::math::JointTransform<peach::math::AxisY, T> joint{
            peach::math::AxisRotation<peach::math::AxisY, T>::from_angle(in.angle),
            in.transform.origin
        };

        in.transform.motion_to_child(in.motion).angular.to_array(out);
        in.transform.motion_to_child(in.motion).linear.to_array(out + 3);
        in.transform.force_to_parent(in.force).angular.to_array(out + 6);
        in.transform.force_to_parent(in.force).linear.to_array(out + 9);

        joint.motion_to_child(in.motion).angular.to_array(out + 12);
        joint.force_to_parent(in.force).linear.to_array(out + 15);
        in.motion.cross_motion(in.motion).linear.to_array(out + 18);
        peach::math::cross_force(in.motion, in.force).angular.to_array(out + 21);

        out[24] = peach::math::power(in.motion, in.force);

        T dense[6][6];
        support::to_dense(in.transform, dense);
        out[25] = dense[4][1];
    }
};


template <typename T>
class SpatialDevice : public ::testing::Test {
};

using Scalars = ::testing::Types<float, double>;

} // namespace


TYPED_TEST_SUITE(SpatialDevice, Scalars);


TYPED_TEST(SpatialDevice, DeviceResultsMatchTheHost)
{
    const double t = support::tol<TypeParam>(1e-5, 1e-12);
    support::Generator<TypeParam> g(1);
    std::vector<Input<TypeParam>> inputs;

    for (int i = 0; i < support::SAMPLES; ++i) {
        inputs.push_back({g.transform(), g.motion(TypeParam{2}), g.force(TypeParam{2}), g.scalar(TypeParam{3})});
    }

    support::expect_device_matches_host<Evaluate<TypeParam>, Input<TypeParam>, TypeParam>(inputs, OUTPUTS, t);
}
