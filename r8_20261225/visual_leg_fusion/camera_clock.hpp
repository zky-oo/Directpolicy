#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <istream>
#include <vector>

namespace r8 {
struct Metadata {
    int64_t mono=0,utc=0,raw=0,index=0,native=0,device=0,mid=0,backend=0,arrival=0,exp=0;
    int64_t original() const { return native-utc+mono; }
    bool read(std::istream& in) {
        return bool(in>>mono>>utc>>raw>>index>>native>>device>>mid>>backend>>arrival>>exp);
    }
};
// The D455 reports exposure center and readout in its own clock. Relate
// *differences* in those readings to monotonic time through UVC. The
// unknown constant sensor-to-UVC delay is NOT identified by this fit.
struct FrameTime {
    int64_t center=0,readout=0;
    double slope=1.,residual_ms=0.;
    int reason=0;
};
class CaptureClock {
    struct Pair { int64_t dev,host; };
    std::deque<Pair> window;
    int64_t prev_index=-1,last_dev=0,prev_wall=0,previous=0,last_mono=0;
    static int64_t epoch_ns(int64_t a,int64_t wall) {
        // The Orin RTC can still read 1970 at boot. Distinguish ms and us
        // by comparison with the local clock, not a fixed Unix-year bound.
        if(a<=0 || wall<1000000000LL || wall>4102444800000000000LL) return 0;
        if(std::llabs(a-wall/1000000LL)<1000LL) return a*1000000LL;
        if(std::llabs(a-wall/1000LL)<1000000LL) return a*1000LL;
        return 0;
    }
    static double median(std::vector<double>& values) {
        const auto m=values.begin()+values.size()/2;
        std::nth_element(values.begin(),m,values.end());
        if(values.size()%2) return *m;
        return .5*(*m+*std::max_element(values.begin(),m));
    }
public:
    int resets=0;
    void reset() { int n=resets+1; *this=CaptureClock(); resets=n; }
    FrameTime update(const Metadata& m) {
        FrameTime ft;
        int64_t b=epoch_ns(m.backend,m.utc),a=epoch_ns(m.arrival,m.utc);
        if(!b || !a || m.utc<=0 || m.mono<=0 || m.device<0 || m.mid<0 ||
           m.exp<1 || m.exp>66500 || b>a+1000000 || a-b>35000000 ||
           m.utc<a || m.utc-a>40000000) { ft.reason=-1; return ft; }
        const uint32_t half=uint32_t(m.device)-uint32_t(m.mid);
        if(half>34000 || std::abs(2.*half-m.exp)>1200) { ft.reason=-2; return ft; }
        const int64_t offset=m.utc-m.mono,host=b-offset;
        if(prev_index!=-1 && (m.index<=prev_index || m.mono<=last_mono)) {
            if(m.index==prev_index || m.mono<=last_mono) { ft.reason=-3; return ft; }
            reset();
        }
        if(prev_index!=-1 && (std::abs(offset-prev_wall)>2000000 ||
           m.index-prev_index>5 || m.mono-last_mono>200000000)) reset();
        int64_t dev=0;
        if(prev_index!=-1) {
            const int64_t delta=uint32_t(m.device)-uint32_t(last_dev);
            if(delta<5000 || delta>200000) reset();
            else dev=window.back().dev+delta*1000LL;
        }
        last_dev=m.device; prev_index=m.index; prev_wall=offset; last_mono=m.mono;
        window.push_back({dev,host});
        if(window.size()>75) window.pop_front();
        // Output is deliberately unavailable during warmup and re-anchoring.
        if(window.size()<12) { ft.reason=-4; return ft; }
        std::vector<double> slopes,intercepts;
        const size_t sep=window.size()/2;
        for(size_t j=sep;j<window.size();j++) {
            const auto& f=window[j-sep]; const auto& z=window[j];
            slopes.push_back(double(z.host-f.host)/(z.dev-f.dev));
        }
        ft.slope=std::clamp(median(slopes),.9990,1.0010);
        for(const auto& p:window)
            intercepts.push_back(double(p.host-host)-ft.slope*double(p.dev-dev));
        const int64_t estimate=host+std::llround(median(intercepts));
        ft.residual_ms=(host-estimate)*1e-6;
        if(std::abs(ft.residual_ms)>3.) { ft.reason=-5; return ft; }
        const int64_t center=estimate-std::llround(half*1000.*ft.slope);
        if(estimate>m.mono || center<=previous || m.mono-center>95000000LL) {
            ft.reason=-6; return ft;
        }
        ft.center=center; ft.readout=estimate;
        previous=center;
        return ft;
    }
};
} // namespace r8
