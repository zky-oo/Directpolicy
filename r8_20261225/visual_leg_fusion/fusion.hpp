#pragma once
// Read-only delayed depth / inertial / contact estimator. No DDS command types.
#include <Eigen/Dense>
#include <array>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>
#include <algorithm>
#include <cmath>
#include <string>

namespace r8 {
using V = Eigen::Vector3d;
using R = Eigen::Matrix3d;
using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using Quat = Eigen::Quaterniond;
using V6 = Eigen::Matrix<double,6,1>;
using R6 = Eigen::Matrix<double,6,6>;
inline R skew(const V& x) {
    R a;
    a << 0.,-x.z(),x.y(), x.z(),0.,-x.x(), -x.y(),x.x(),0.;
    return a;
}
inline R expSO3(const V& v) {
    const double t = v.norm();
    if (t < 1e-9) return R::Identity()+skew(v);
    return Eigen::AngleAxisd(t,v/t).toRotationMatrix();
}
inline V logSO3(const R& rot) {
    Eigen::AngleAxisd a(rot);
    return a.axis()*a.angle();
}
inline R rz(double a) { return Eigen::AngleAxisd(a,V::UnitZ()).toRotationMatrix(); }
inline R ry(double a) { return Eigen::AngleAxisd(a,V::UnitY()).toRotationMatrix(); }
inline R rx(double a) { return Eigen::AngleAxisd(a,V::UnitX()).toRotationMatrix(); }
inline double yaw(const R& r) { return std::atan2(r(1,0),r(0,0)); }

struct Pose {
    V p = V::Zero();
    R rot = R::Identity(); // body to navigation with initial heading removed
};
struct State : Pose {
    V v=V::Zero(),ba=V::Zero(),bg=V::Zero(),bl=V::Zero();
};
struct Sample {
    double t=0;
    Quat orientation = Quat::Identity();
    V gyro=V::Zero(),accel=V::Zero();
    std::array<double,15> q{},dq{};
    std::array<double,2> knee{}; // signed torque estimate, optional, zero if absent
    bool good() const;
    Sample between(const Sample& next,double when) const;
};
struct Camera {
    V mount=V::Zero();
    R basis=R::Identity();
    int width=0,height=0;
    double fx=0,fy=0,cx=0,cy=0;
    bool good() const;
};
struct Surf {
    V x=V::Zero(),n=V::Zero(); // position and surface normal in the pelvis
    int tag=0; // 1 gravity-aligned tread, 2 wall/riser, 3 slope, 4 ledge
};
struct Scan {
    Camera k;
    R body_from_cam;
    V origin;
    int stride=0,nx=0,ny=0,points=0,edges=0;
    std::vector<Surf> plane,edge;
    Scan(const Camera&,const Sample&,const uint16_t*,bool edges);
};
struct Geometry {
    R6 gram=R6::Zero();
    V6 gradient=V6::Zero();
    double weighted_sq=0.,weight=0.;
    int tested=0,matched=0,edges=0,cells=0,rejected=0;
    double rms() const { return weight>0. ? std::sqrt(weighted_sq/weight) : 0.; }
};
Geometry match(const Scan&,const Pose&,const Scan&,const Pose&);
struct Clone {
    Pose pose;
    double t = -1.;
    int slot=-1;
    std::shared_ptr<const Scan> scan;
};
struct Report {
    int code=0,rank=0,points=0,edges=0,matches=0,edge_matches=0,cells=0;
    double lag=0.,rms=0.,nis=0.,dp=0.,dtheta=0.,dv=0.,dba=0.,dbg=0.,dbl=0.;
    V support=V::Zero();
};
enum class SensorMode : int { InertialLeg=0, Surfaces=1, SurfacesAndEdges=2 };

class Fusion {
public:
    // Left orientation errors in navigation axes, accelerometer and gyro biases
    // in body axes, and contact-velocity bias in navigation axes.
    enum { P=0, VEL=3, ATT=6, BA=9, BG=12, BL=15, CP=18, CR=21, N=24, M=12, MAX=N+M*6 };
    SensorMode mode;
    State x;
    Pose contact;
    Sample last_contact;
    void clone_core(int slot);
    void reset_contact(const Sample&);
    Mat cov;
    R world=R::Identity();
    double t=-1.,next_leg=-1.,next_att=-1.,quiet=0.,free_s=0.;
    int n=N, n_leg=0,n_zupt=0,n_updates=0;
    std::deque<Clone> clones;
    std::deque<Clone> history; // solved poses only, without pixels, up to six seconds
    explicit Fusion(SensorMode m=SensorMode::SurfacesAndEdges);
    void reset(const Sample&);
    void propagate(const Sample&,const Sample&);
    Report observe(const Sample&,const Camera&,const uint16_t*);
    bool lookup(double stamp,Pose& pose) const;
    bool sane() const;
    double min_eig() const;
private:
    bool correct(const Mat&,const Vec&,const Vec&,double,Report* = nullptr);
    void inject(const Vec&);
    void add_pose(const std::shared_ptr<Scan>&);
    void leg(const Sample&,double);
    bool visual(const Clone&,const Geometry&,Report&);
};

// Driver takes samples in measurement order. Depth is consumed only when
// bracketing encoder readings have arrived. Delayed updates never use an
// arrival pose as the capture pose. The extrapolation is an independent copy.
class Stream {
public:
    Fusion filter;
    std::deque<Sample> fifo;
    Sample previous;
    bool initialized=false;
    int resets=0;
    double last_frame=-1.,last_input=-1.,epoch=-1.;
    Report last;
    Camera cal;
    bool has_cal=false;
    explicit Stream(SensorMode m) : filter(m) {}
    void clear();
    int push(const Sample&);
    int depth(double stamp,double available,const Camera&,const uint16_t*);
    int advance(double stamp);
    bool predict(double when,State& result) const;
};
} // namespace r8
