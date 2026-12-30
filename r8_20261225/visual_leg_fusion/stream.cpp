#include "fusion.hpp"
#include <limits>

namespace r8 {
bool Sample::good() const {
    if(!std::isfinite(t) || t<0. || !(orientation.norm()>.97 && orientation.norm()<1.03)
       || !(gyro.norm()<35.) || !(accel.norm()<250.)) return false;
    for(int i=0;i<15;i++) if(!(std::abs(q[i])<7. && std::abs(dq[i])<80.)) return false;
    for(double a:knee) if(!(std::abs(a)<500.)) return false;
    return true;
}
Sample Sample::between(const Sample& b,double when) const {
    const double u=(when-t)/(b.t-t);
    Sample a;
    a.orientation=orientation.normalized().slerp(u,b.orientation.normalized());
    a.t=when;
    a.gyro=gyro+u*(b.gyro-gyro);
    a.accel=accel+u*(b.accel-accel);
    for(int i=0;i<15;i++) {
        a.q[i]=q[i]+u*(b.q[i]-q[i]);
        a.dq[i]=dq[i]+u*(b.dq[i]-dq[i]);
    }
    for(int i=0;i<2;i++) a.knee[i]=knee[i]+u*(b.knee[i]-knee[i]);
    return a;
}
void Stream::clear() {
    int count=resets+1;
    *this=Stream(filter.mode);
    resets=count;
}
int Stream::push(const Sample& s) {
    if(!s.good()) { clear(); return -1; }
    if(s.t<=last_input) return -2;
    bool gap=(last_input>=0. && s.t-last_input>.0300001) ||
        (!fifo.empty() && (fifo.size()>=3000 || s.t-fifo.front().t>2.));
    if(gap) clear();
    if(!initialized) {
        filter.reset(s); epoch=s.t; initialized=true;
        previous=s;
    } else fifo.push_back(s);
    last_input=s.t;
    return gap?1:0;
}
int Stream::advance(double stamp) {
    if(!initialized || !std::isfinite(stamp) || stamp<previous.t-1e-8 || stamp>last_input+1e-8)
        return -10;
    while(!fifo.empty() && fifo.front().t<=stamp+1e-8) {
        filter.propagate(previous,fifo.front());
        previous=fifo.front(); fifo.pop_front();
    }
    if(stamp>previous.t+1e-8 && !fifo.empty()) {
        Sample s=previous.between(fifo.front(),stamp);
        filter.propagate(previous,s); previous=s;
    }
    if(!filter.sane()) { clear(); return -13; }
    return 0;
}
int Stream::depth(double stamp,double available,const Camera& cam,const uint16_t* data) {
    if(!std::isfinite(stamp) || !std::isfinite(available) || !cam.good() || !data) return -11;
    if(!initialized || stamp<epoch || stamp>last_input+1e-8 ||
       stamp<previous.t-1e-8 || available<stamp || available-stamp>.1000001 ||
       last_input-stamp>.1000001 || available+1e-8<last_input) return -10;
    if(stamp<=last_frame+1e-8) return -12;
    if(has_cal && (cam.width!=cal.width || cam.height!=cal.height ||
       std::abs(cam.fx-cal.fx)>.001 || std::abs(cam.fy-cal.fy)>.001 ||
       std::abs(cam.cx-cal.cx)>.001 || std::abs(cam.cy-cal.cy)>.001 ||
       (cam.mount-cal.mount).norm()>1e-7 || (cam.basis-cal.basis).norm()>1e-7)) {
        clear(); return -14;
    }
    if(last_frame>=0 && stamp-last_frame>.2000001) {
        // Do not bridge disjoint visual sessions. Keep pending samples in time order.
        auto queued=std::move(fifo);
        clear();
        for(auto& s:queued) if(s.t>=stamp-.04) push(s);
        if(!initialized || epoch>stamp) return -15;
    }
    int code=advance(stamp);
    if(code) return code;
    last_frame=stamp; cal=cam; has_cal=true;
    last=filter.observe(previous,cam,data);
    if(!filter.sane()) { clear(); return -13; }
    return last.code;
}
bool Stream::predict(double when,State& result) const {
    if(!initialized || !std::isfinite(when) || when<filter.t-1e-8 ||
       when>last_input+1e-8 || when-filter.t>.1000001) return false;
    if(std::abs(when-filter.t)<1e-8) { result=filter.x; return true; }
    // A marginal prediction needs no old clone blocks. The authoritative
    // delayed posterior is untouched. Never integrate past the last IMU.
    Fusion f(filter.mode);
    f.t=filter.t; f.x=filter.x; f.world=filter.world;
    f.contact=filter.contact; f.last_contact=filter.last_contact;
    f.next_att=filter.next_att; f.next_leg=filter.next_leg;
    f.quiet=filter.quiet; f.free_s=filter.free_s;
    f.cov.topLeftCorner(Fusion::N,Fusion::N)=filter.cov.topLeftCorner(Fusion::N,Fusion::N);
    Sample a=previous;
    for(const auto& s:fifo) {
        if(s.t>=when-1e-8) {
            f.propagate(a,s.t>when+1e-8?a.between(s,when):s);
            if(!f.sane()) return false;
            result=f.x; return true;
        }
        f.propagate(a,s); a=s;
    }
    return false;
}
} // namespace r8

// A small versioned, row-major ABI for the exact C++ filter on every replay.
namespace {
using namespace r8;
void pose_row(const Pose& x,double* out) {
    Quat q(x.rot); q.normalize();
    Eigen::Map<V> pos(out);
    pos=x.p;
    out[3]=q.w(); out[4]=q.x(); out[5]=q.y(); out[6]=q.z();
}
}
extern "C" {
int r8_abi() { return 1; }
Stream* r8_create(int mode) {
    if(mode<0 || mode>2) return nullptr;
    return new Stream(static_cast<SensorMode>(mode));
}
void r8_destroy(Stream* st) { delete st; }
int r8_push(Stream* st,const double* y) {
    Sample s;
    s.t=y[0]; s.orientation=Quat(y[1],y[2],y[3],y[4]);
    s.gyro=Eigen::Map<const V>(y+5); s.accel=Eigen::Map<const V>(y+8);
    std::copy_n(y+11,15,s.q.data()); std::copy_n(y+26,15,s.dq.data());
    std::copy_n(y+41,2,s.knee.data());
    return st->push(s);
}
int r8_depth(Stream* st,double stamp,double available,const double* k,int width,int height,const uint16_t* raw) {
    Camera c;
    c.width=width; c.height=height; c.fx=k[0]; c.fy=k[1]; c.cx=k[2]; c.cy=k[3];
    c.mount=Eigen::Map<const V>(k+4); c.basis=rz(k[9])*ry(k[8])*rx(k[7]);
    return st->depth(stamp,available,c,raw);
}
int r8_step(Stream* st,double t) { return st->advance(t); }
int r8_lookup(Stream* st,double t,double* z) {
    Pose p;
    if(!st->filter.lookup(t,p)) return 0;
    pose_row(p,z);
    return 1;
}
int r8_state(Stream* st,double when,double* z) {
    State x;
    if(!st->predict(when,x)) return 0;
    pose_row(x,z);
    for(int i=0;i<3;i++) {
        z[7+i]=x.v[i]; z[10+i]=x.ba[i]; z[13+i]=x.bg[i]; z[16+i]=x.bl[i];
    }
    z[19]=st->filter.n_leg; z[20]=st->filter.n_zupt; z[21]=st->filter.n_updates;
    z[22]=st->resets; z[23]=st->filter.t; z[24]=st->epoch;
    return 1;
}
void r8_report(Stream* st,double* z) {
    const Report& s=st->last;
    const double r[]={double(s.code),double(s.rank),double(s.points),double(s.edges),
        double(s.matches),double(s.edge_matches),double(s.cells),s.lag,s.rms,s.nis,s.dp,
        s.dtheta,s.dv,s.dba,s.dbg,s.dbl,s.support.x(),s.support.y(),s.support.z()};
    std::copy_n(r,19,z);
}
double r8_min_eig(Stream* st) { return st->filter.min_eig(); }
}
