// Independent read-only G1 probe. No LowCmd type, inference socket, service
// manager, actuator output, depth-device options or writes to robot IPC.
#include "fusion.hpp"
#include "camera_clock.hpp"
#include "companion.hpp"
#include "paired_trace.hpp"
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>

namespace {
using namespace r8;
using Low=unitree_hg::msg::dds_::LowState_;
using Clock=std::chrono::steady_clock;
int64_t mono() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
#pragma pack(push,1)
struct DepthFileHeader {
    char magic[8]; int64_t ns; uint16_t w,h; float fx,fy,cx,cy;
};
#pragma pack(pop)
static_assert(sizeof(DepthFileHeader)==36);
struct Source {
    std::mutex mutex;
    std::deque<Sample> q;
    uint32_t tick=0;
    int dropped=0;
    unitree::robot::ChannelSubscriber<Low> sub;
    Source():sub("rt/lowstate") {
        sub.InitChannel([this](const void* raw){
            const auto& msg=*static_cast<const Low*>(raw);
            Sample s; s.t=mono()*1e-9;
            const auto& imu=msg.imu_state();
            const auto& qt=imu.quaternion();
            s.orientation=Quat(qt[0],qt[1],qt[2],qt[3]);
            for(int j=0;j<3;j++) { s.gyro[j]=imu.gyroscope()[j]; s.accel[j]=imu.accelerometer()[j]; }
            for(int j=0;j<15;j++) {
                const auto& m=msg.motor_state()[j]; s.q[j]=m.q(); s.dq[j]=m.dq();
                if(j==3||j==9) s.knee[j/6]=m.tau_est();
            }
            std::lock_guard<std::mutex> lock(mutex);
            if(tick && uint32_t(msg.tick()-tick)>1) ++dropped;
            tick=msg.tick();
            if(q.size()>=2048) { q.pop_front(); ++dropped; }
            q.push_back(s);
        },0); // Direct minimal callback. A one-slot worker loses ticks under load.
    }
    int take(std::deque<Sample>& v) {
        std::lock_guard<std::mutex> lock(mutex); v.swap(q); return dropped;
    }
};

bool sample_capture(const Companion& trial,int64_t native,int64_t centered) {
    const auto& s=trial.prev;
    double data[44]={};
    data[0]=native*1e-9; data[1]=centered*1e-9; data[2]=trial.epoch;
    const auto p=trial.b2.pos_o();
    std::copy_n(p.data(),3,data+3); data[6]=trial.b2.yaw_o();
    std::copy_n(s.orientation.coeffs().data(),4,data+7);
    std::copy_n(s.q.data(),15,data+11);
    std::copy_n(s.dq.data(),15,data+26);
    std::copy_n(s.gyro.data(),3,data+41);
    const int fd=open("capture.pending",O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600);
    if(fd<0) return false;
    const bool ok=write(fd,data,sizeof(data))==sizeof(data);
    return close(fd)==0 && ok && std::rename("capture.pending","capture.bin")==0;
}
struct Entry {
    int64_t original,center;
    int code;
    V support;
};
struct Writer {
    std::deque<Entry> rows;
    double epoch=-1.;
    int serial=0;
    bool publish(const Stream& st,int64_t original,int64_t center) {
        if(epoch!=st.epoch) { epoch=st.epoch; rows.clear(); ++serial; }
        while(!rows.empty() && (center-rows.front().center>5500000000LL || rows.size()>=180))
            rows.pop_front();
        rows.push_back({original,center,st.last.code,st.last.support});
        // Caller must provide an empty private working directory. Atomic
        // rename keeps the optional diagnostic reader off the controller path.
        const int fd=open("poses.pending",O_WRONLY|O_CREAT|O_EXCL|O_NOFOLLOW,0600);
        if(fd<0) return false;
        auto out=fdopen(fd,"wb");
        if(!out) { close(fd); return false; }
        const double head[]={81203.,double(serial),epoch,double(mono())*1e-9,double(rows.size())};
        bool ok=std::fwrite(head,sizeof(head),1,out)==1;
        for(auto& v:rows) {
            Pose p;
            if(!st.filter.lookup(v.center*1e-9,p)) { ok=false; break; }
            const double z[]={v.original*1e-9,v.center*1e-9,p.p.x(),p.p.y(),p.p.z(),yaw(p.rot),
                              double(v.code),v.support.x(),v.support.y(),v.support.z()};
            ok=ok && std::fwrite(z,sizeof(z),1,out)==1;
        }
        if(std::fclose(out)!=0) ok=false;
        return ok && std::rename("poses.pending","poses.bin")==0;
    }
};
}
int main(int argc,char** argv) {
    if(argc!=2 || (std::string(argv[1])!="--shadow" && std::string(argv[1])!="--probe" && std::string(argv[1])!="--twin" && std::string(argv[1])!="--record")) {
        std::cerr<<"Use --probe, --shadow --twin or --record and feed camera_probe.py metadata on stdin\n"; return 2;
    }
    const bool twin=std::string(argv[1])=="--twin";
    const bool record=std::string(argv[1])=="--record";
    const bool save=twin || std::string(argv[1])=="--shadow";
    struct stat info{};
    if((save || record) && (stat(".",&info)!=0 || info.st_uid!=geteuid() || (info.st_mode&0077) ||
                access("poses.bin",F_OK)==0 || access("poses.pending",F_OK)==0 || access("capture.bin",F_OK)==0)) return 3;
    Trace trace;
    if(record && !trace.begin()) return 8;
    unitree::robot::ChannelFactory::Instance()->Init(0,"eth0");
    Source source;
    Stream st(SensorMode::SurfacesAndEdges);
    CaptureClock clock;
    Writer writer;
    Companion companion;
    Metadata m;
    std::vector<uint16_t> pixels(480*270);
    int total=0,pair=0,clock_bad=0,depth_bad=0,imu_bad=0,frames=0,imu=0,miss=0,updates=0;
    int clock_epoch=0;
    Camera cam;
    // The launcher pins the SHA256 of the exact file that supplied these values.
    cam.mount=V(.09,0,.0939);
    cam.basis=ry(38.22*std::acos(-1.)/180.)*rx(2.73*std::acos(-1.)/180.);
    cam.width=480; cam.height=270;
    std::cout<<"seq t lag_global_ms lag_mid_ms proc_ms samples tick_gap_count resets code "
        "rank points edges matches edge_matches cells lag rms nis dp dtheta dv dba dbg dbl "
        "support_x support_y support_z x y z yaw vx vy vz bax bay baz bgx bgy bgz blx bly blz "
        "knee_l knee_r waist_yaw waist_roll waist_pitch max_joint_speed\n"<<std::setprecision(11);
    while(total<20000 && m.read(std::cin)) {
        ++total;
        auto ft=clock.update(m);
        if(clock_epoch!=clock.resets) { st.clear(); clock_epoch=clock.resets; }
        if(ft.reason!=0) { ++clock_bad; continue; }
        DepthFileHeader head{};
        std::ifstream file("/dev/shm/g1_native_depth/frame.bin",std::ios::binary);
        if(!file.read(reinterpret_cast<char*>(&head),sizeof(head)) ||
           std::memcmp(head.magic,"G1DPDEP1",8) || head.w!=480 || head.h!=270 ||
           std::llabs(head.ns-m.original())>400000 ||
           !file.read(reinterpret_cast<char*>(pixels.data()),pixels.size()*2) ||
           file.peek()!=std::char_traits<char>::eof()) { ++depth_bad; continue; }
        cam.fx=head.fx; cam.fy=head.fy; cam.cx=head.cx; cam.cy=head.cy;
        if(!(std::abs(cam.fx-245.432)<.08 && std::abs(cam.fy-245.432)<.08 &&
             std::abs(cam.cx-233.463)<.08 && std::abs(cam.cy-135.397)<.08)) {
            std::cerr<<"Intrinsics mismatch\n"; return 4;
        }
        ++pair;
        const auto begin=mono();
        std::deque<Sample> states;
        miss=source.take(states);
        bool invalid=false;
        for(auto& s:states) { if(st.push(s)<0) { ++imu_bad; invalid=true; } ++imu; }
        if(invalid || states.empty()) { ++imu_bad; if(record) return 9; continue; }
        const auto avail=mono();
        const int code=st.depth(ft.center*1e-9,avail*1e-9,cam,pixels.data());
        if(!trace.add(m.index,head.ns,ft.center,avail,cam,pixels.data(),states,miss,code,st.filter.x)) return 8;
        if(code<=-10) { ++imu_bad; continue; }
        ++frames;
        if(code==1) ++updates;
        if(save && !writer.publish(st,twin?ft.center:head.ns,ft.center)) { std::cerr<<"Snapshot write failed\n"; return 5; }
        if(twin && (!companion.through(st,states) || !sample_capture(companion,head.ns,ft.center))) {
            std::cerr<<"Independent companion unavailable\n"; return 7;
        }
        double elapsed=(mono()-begin)*1e-6;
        const auto& r=st.last;
        const auto& x=st.filter.x;
        const auto& s=st.previous;
        double max_speed=0;
        for(auto a:s.dq) max_speed=std::max(max_speed,std::abs(a));
        std::cout<<m.index<<" "<<ft.center*1e-9<<" "<<(avail-head.ns)*1e-6<<" "<<(avail-ft.center)*1e-6
            <<" "<<elapsed<<" "<<states.size()<<" "<<miss<<" "<<st.resets<<" "<<code<<" "<<r.rank
            <<" "<<r.points<<" "<<r.edges<<" "<<r.matches<<" "<<r.edge_matches<<" "<<r.cells<<" "<<r.lag
            <<" "<<r.rms<<" "<<r.nis<<" "<<r.dp<<" "<<r.dtheta<<" "<<r.dv<<" "<<r.dba<<" "<<r.dbg<<" "<<r.dbl
            <<" "<<r.support.transpose()<<" "<<x.p.transpose()<<" "<<yaw(x.rot)<<" "<<x.v.transpose()
            <<" "<<x.ba.transpose()<<" "<<x.bg.transpose()<<" "<<x.bl.transpose()<<" "<<s.knee[0]<<" "<<s.knee[1]
            <<" "<<s.q[12]<<" "<<s.q[13]<<" "<<s.q[14]<<" "<<max_speed<<"\n";
    }
    if(!trace.finish()) return 8;
    std::cerr<<"metadata "<<total<<" paired "<<pair<<" clock_skip "<<clock_bad<<" clock_resets "
        <<clock.resets<<" bad_depth "<<depth_bad<<" bad_imu "<<imu_bad<<" imu "<<imu
        <<" tick_gaps "<<miss<<" frames "<<frames<<" visual_updates "<<updates
        <<" resets "<<st.resets<<" min_eig "<<st.filter.min_eig()<<"\n";
    return frames<2?6:0;
}
