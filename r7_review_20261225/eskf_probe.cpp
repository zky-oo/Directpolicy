// Offline only. Compile against the unmodified, archived ImuLegESKF.h.
#include "ImuLegESKF.h"
#include <vector>
#include <cstddef>

struct Lane {
    ImuLegESKF estimator;
    Eigen::Vector3d velocity;
};

// A packet holds simulator attitude in XYZW, world linear/angular velocities,
// and 12 leg angles and rates. Neither position nor contact force is read.
extern "C" Lane* start_probe(int count) { return new Lane[count]; }
extern "C" void end_probe(Lane* lanes) { delete[] lanes; }
extern "C" void observe(Lane* lanes, int count, const double* in,
                       double* out, double dt, int reset, int publish) {
    for (int i=0; i<count; ++i, in+=34, out+=9) {
        auto& l=lanes[i];
        auto& est=l.estimator;
        const double quat[4]={in[3],in[0],in[1],in[2]};
        const auto R=Eigen::Quaterniond(quat[0],quat[1],quat[2],quat[3]).normalized().toRotationMatrix();
        const Eigen::Vector3d v(in[4],in[5],in[6]);
        const Eigen::Vector3d w(in[7],in[8],in[9]);
        Eigen::Vector3d g(0.,0.,ImuLegESKF::kGravity);
        if (!reset) g+=(v-l.velocity)/dt;
        const Eigen::Vector3d acc=R.transpose()*g;
        const Eigen::Vector3d gyro=R.transpose()*w;
        l.velocity=v;
        if (reset) {
            double joints[29]={}, rates[29]={};
            std::copy_n(in+10,12,joints);
            std::copy_n(in+22,12,rates);
            est.reset(quat,acc.data(),joints,rates);
        } else {
            est.step(quat,gyro.data(),acc.data(),in+10,in+22,dt);
        }
        if (!publish) continue;
        est.commitPublishAccum();
        for (int j=0;j<3;++j) out[j]=est.pos_o()[j];
        out[3]=est.yaw_o();
        out[4]=est.valid();
        out[5]=est.contact_prob(0);
        out[6]=est.contact_prob(1);
        out[7]=est.foot_accepted(0);
        out[8]=est.foot_accepted(1);
    }
}
