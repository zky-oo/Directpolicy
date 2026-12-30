#pragma once
#include "fusion.hpp"
#include "ImuLegESKF.h"

namespace r8 {
// A private, read-only B2 reference for the shadow map twin. This copy commits
// at depth-capture intervals. It is never linked to g1_ctrl or its publishers.
struct Companion {
    ImuLegESKF b2;
    std::deque<Sample> pending;
    Sample prev;
    double epoch=-1.;
    bool active=false;
    void step(const Sample& s) {
        const auto& q=s.orientation;
        const double wxyz[]={q.w(),q.x(),q.y(),q.z()};
        if(!active) {
            double qs[29]={},dqs[29]={};
            std::copy_n(s.q.data(),15,qs); std::copy_n(s.dq.data(),15,dqs);
            b2.setVariant(ImuLegESKF::Variant::kB2NoEdge);
            b2.reset(wxyz,s.accel.data(),qs,dqs); active=true;
        } else if(s.t>prev.t) {
            b2.step(wxyz,s.gyro.data(),s.accel.data(),s.q.data(),s.dq.data(),s.t-prev.t);
        }
        prev=s;
    }
    bool through(const Stream& st,const std::deque<Sample>& incoming) {
        if(epoch!=st.epoch) { active=false; pending.clear(); epoch=st.epoch; }
        for(auto& a:incoming) if(a.good() && a.t>=epoch) pending.push_back(a);
        while(!pending.empty() && pending.front().t<=st.previous.t+1e-9) {
            step(pending.front()); pending.pop_front();
        }
        if(active && st.previous.t-prev.t>.0300001) return false;
        step(st.previous);
        if(!b2.valid()) return false;
        b2.commitPublishAccum();
        return true;
    }
};
} // namespace r8
