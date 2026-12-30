#pragma once
// Explicit offline replay, not IPC. Only the 96 columns actually consulted by
// Scan are kept. For the reviewed 480 x 270 intrinsics, every accessed u is
// 2 modulo 5, including the vertical sub-pixel ledge refinement.
#include "fusion.hpp"
#include <array>
#include <cstring>
#include <cstdio>

namespace r8 {
struct Trace {
    static constexpr size_t limit = 128u * 1024 * 1024;
    FILE* file=nullptr;
    size_t bytes=0,records=0;
    bool write(const void* a,size_t n) {
        if(!file || bytes+n>limit || std::fwrite(a,1,n,file)!=n) return false;
        bytes+=n;
        return true;
    }
    bool begin() {
        file=std::fopen("pairs.partial","wbx");
        return file && write("R8LIV003",8);
    }
    bool add(int64_t index,int64_t native,int64_t center,int64_t arrival,
             const Camera& k,const uint16_t* depth,const std::deque<Sample>& states,
             int dropped,int code,const State& x) {
        if(!file) return true;
        if(states.empty() || states.size()>2048 || k.width!=480 || k.height!=270) return false;
        const int64_t hdr[]={index,native,center,arrival,int64_t(states.size()),dropped,code};
        const double cam[]={k.fx,k.fy,k.cx,k.cy,x.p.x(),x.p.y(),x.p.z(),yaw(x.rot)};
        if(!write(hdr,sizeof(hdr)) || !write(cam,sizeof(cam))) return false;
        for(const auto& s:states) {
            std::array<double,43> v{};
            v[0]=s.t; v[1]=s.orientation.w(); v[2]=s.orientation.x();
            v[3]=s.orientation.y(); v[4]=s.orientation.z();
            for(int i=0;i<3;i++) { v[5+i]=s.gyro[i]; v[8+i]=s.accel[i]; }
            std::copy(s.q.begin(),s.q.end(),v.begin()+11);
            std::copy(s.dq.begin(),s.dq.end(),v.begin()+26);
            v[41]=s.knee[0]; v[42]=s.knee[1];
            if(!write(v.data(),v.size()*sizeof(double))) return false;
        }
        std::array<uint16_t,96*270> out{};
        for(int j=0;j<270;j++) for(int i=0;i<96;i++) out[j*96+i]=depth[j*480+5*i+2];
        if(!write(out.data(),out.size()*sizeof(uint16_t))) return false;
        ++records;
        return true;
    }
    bool finish() {
        if(!file) return true;
        const int64_t tail[]={-1,int64_t(records),int64_t(bytes),0,0,0,0};
        const bool ok=write(tail,sizeof(tail));
        bool closed=std::fclose(file)==0; file=nullptr;
        return ok && closed;
    }
    ~Trace(){ if(file) std::fclose(file); }
};
}
