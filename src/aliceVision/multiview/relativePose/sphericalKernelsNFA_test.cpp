// This file is part of the AliceVision project.
// Copyright (c) 2026 AliceVision contributors.
// This Source Code Form is subject to the terms of the Mozilla Public License,
// v. 2.0. If a copy of the MPL was not distributed with this file,
// You can obtain one at https://mozilla.org/MPL/2.0/.

#include <aliceVision/camera/Equirectangular.hpp>
#include <aliceVision/multiview/relativePose/RelativeSphericalKernel.hpp>
#include <aliceVision/multiview/relativePose/RotationSphericalKernel.hpp>
#include <aliceVision/numeric/numeric.hpp>

#include <cmath>
#include <random>
#include <vector>

#define BOOST_TEST_MODULE sphericalKernelsNFA

#include <boost/test/unit_test.hpp>
#include <boost/test/tools/floating_point_comparison.hpp>

using namespace aliceVision;

namespace {

// Full-sphere camera so that any direction has an observation
const camera::Equirectangular & sphereCamera()
{
    static const camera::Equirectangular cam(4000, 2000, 4000.0 / (2.0 * M_PI), 2000.0 / M_PI, 0.0, 0.0);
    return cam;
}

Vec3 randomDirection(std::mt19937 & rng)
{
    std::normal_distribution<double> n(0.0, 1.0);
    return Vec3(n(rng), n(rng), n(rng)).normalized();
}

/**
 * @brief Pair independent random directions: this is the a contrario background model.
 */
void randomObservations(std::mt19937 & rng, std::size_t count, std::vector<Vec2> & obs1, std::vector<Vec2> & obs2)
{
    const auto & cam = sphereCamera();
    obs1.clear();
    obs2.clear();
    for (std::size_t i = 0; i < count; ++i)
    {
        obs1.push_back(cam.project(randomDirection(rng).homogeneous(), false));
        obs2.push_back(cam.project(randomDirection(rng).homogeneous(), false));
    }
}

double empiricalProbability(const std::vector<double> & errors, double e)
{
    std::size_t count = 0;
    for (double err : errors)
    {
        if (err <= e)
        {
            ++count;
        }
    }
    return double(count) / double(errors.size());
}

template<typename KernelT>
void checkBackgroundModel(const KernelT & kernel, const Mat3 & model, const std::vector<double> & thresholds)
{
    std::vector<double> errors(kernel.nbSamples());
    kernel.errors(robustEstimation::Mat3Model(model), errors);

    for (double e : thresholds)
    {
        // NACRANSAC models P(error <= e) for an outlier as alpha0 * e^dim
        const double predicted = std::pow(10.0, kernel.logalpha0()) * std::pow(e, kernel.errorVectorDimension());
        const double measured = empiricalProbability(errors, e);

        BOOST_TEST_MESSAGE("e = " << e << " predicted = " << predicted << " measured = " << measured);
        BOOST_CHECK_CLOSE(measured, predicted, 10.0);
    }
}

}  // namespace

BOOST_AUTO_TEST_CASE(SphericalKernels_ObservationRoundTrip)
{
    // Sanity check of the test setup: directions survive project / lift
    std::mt19937 rng(0);
    const auto & cam = sphereCamera();
    for (int i = 0; i < 1000; ++i)
    {
        const Vec3 d = randomDirection(rng);
        const Vec2 p = cam.project(d.homogeneous(), false);
        const Vec3 back = cam.toUnitSphere(cam.removeDistortion(cam.ima2cam(p)));
        BOOST_CHECK_SMALL((back - d).norm(), 1e-9);
    }
}

BOOST_AUTO_TEST_CASE(RelativeSphericalKernel_AContrarioModel)
{
    std::mt19937 rng(42);
    std::vector<Vec2> obs1, obs2;
    randomObservations(rng, 400000, obs1, obs2);

    const auto & cam = sphereCamera();
    const multiview::relativePose::RelativeSphericalKernel kernel(cam, cam, obs1, obs2);

    BOOST_CHECK_EQUAL(kernel.errorVectorDimension(), 1.0);

    const Mat3 R = RotationAroundX(0.3) * RotationAroundY(-0.7) * RotationAroundZ(1.1);
    const Vec3 t = Vec3(0.4, -1.0, 0.25).normalized();
    const Mat3 E = CrossProductMatrix(t) * R;

    checkBackgroundModel(kernel, E, {0.005, 0.01, 0.02, 0.05});
}

BOOST_AUTO_TEST_CASE(RotationSphericalKernel_AContrarioModel)
{
    std::mt19937 rng(7);
    std::vector<Vec2> obs1, obs2;
    randomObservations(rng, 400000, obs1, obs2);

    const auto & cam = sphereCamera();
    const multiview::relativePose::RotationSphericalKernel kernel(cam, cam, obs1, obs2);

    BOOST_CHECK_EQUAL(kernel.errorVectorDimension(), 2.0);

    const Mat3 R = RotationAroundX(-0.2) * RotationAroundY(0.9) * RotationAroundZ(0.4);

    checkBackgroundModel(kernel, R, {0.05, 0.1, 0.2});
}
