
#include <gtest/gtest.h>

#include <vector>

#include "peach_math/scalar.hpp"
#include "support/device.cuh"


namespace {

struct ClampInput {
    float value;
    float lower;
    float upper;
};


struct EvaluateClamp {

    PEACH_HD void operator()(
        const ClampInput& in,
        float* out
    ) const
    {
        out[0] = peach::math::clamp(in.value, in.lower, in.upper);
    }
};

} // namespace


TEST(Scalar, ClampBoundsValueToInterval)
{
    EXPECT_EQ(peach::math::clamp(-2.0f, -1.0f, 1.0f), -1.0f);
    EXPECT_EQ(peach::math::clamp(0.25f, -1.0f, 1.0f), 0.25f);
    EXPECT_EQ(peach::math::clamp(3.5f, -1.0f, 1.0f), 1.0f);
    EXPECT_EQ(peach::math::clamp(-1.0f, -1.0f, 1.0f), -1.0f);
    EXPECT_EQ(peach::math::clamp(1.0f, -1.0f, 1.0f), 1.0f);
}

TEST(Scalar, ClampDeviceMatchesHost)
{
    std::vector<ClampInput> inputs;

    for (int i = 0; i < support::SAMPLES; ++i) {
        const float value = -3.0f + 0.1f * static_cast<float>(i);
        inputs.push_back({value, -1.0f, 1.5f});
    }

    support::expect_device_matches_host<EvaluateClamp>(inputs, 1, 0.0);
}
