"""Replay with live Eigen header. C++17. Data injected through stdin. No robot interfaces."""
from pathlib import Path
import os,sys,subprocess,zipfile,tempfile
src=Path(sys.argv[2]).resolve()
h=(src/'State_Diffusion.h').read_text()
stub="""
#include "ImuLegESKF.h"
#include <iostream>
#include <iomanip>
#include <cassert>
"""+h[h.index('#pragma pack(push'):h.index('class State_Diffusion')]+"""
int main(int argc,char**argv) {
 ImuLegESKF a;
 bool shadow=std::stoi(argv[1]);
 if(shadow) a.setVariant(ImuLegESKF::Variant::kB3GeomC10);
 EskfTraceSample s{};
 double peak=0, peakvel=0, elapsed=0, longest=0;
 int cnt=0, bad=0, zupt=0,rej=0;
 uint64_t last=0;
 while(std::cin.read((char*)&s,sizeof(s))) {
    if(!cnt){
      double quat[4],q[29]={},dq[29]={};
      for(int i=0;i<4;i++)quat[i]=s.quat_wxyz[i];
      bool ok=false;
      Eigen::Matrix3d R=ImuLegESKF::quatWxyzToRot(quat,ok);
      Eigen::Vector3d b(s.prim_ba[0],s.prim_ba[1],s.prim_ba[2]);
      Eigen::Vector3d acc0=R.transpose()*Eigen::Vector3d(0.,0.,ImuLegESKF::kGravity)+b;
      for(int i=0;i<4;++i){
        ImuLegESKF pre;
        pre.reset(quat,acc0.data(),q,dq);
        pre.step(s.quat_wxyz,s.gyro_b,s.accel_b,s.q_legs,s.dq_legs,s.dt_s);
        acc0+=b-pre.b_a();
      }
      a.reset(quat,acc0.data(),q,dq);
    }
    double dt=last ? (s.stamp_ns-last)*1e-9:s.dt_s;
    last=s.stamp_ns;
    a.step(s.quat_wxyz,s.gyro_b,s.accel_b,s.q_legs,s.dq_legs,dt);
    if(s.pub_seq!=a.pub_seq())a.commitPublishAccum();
    assert(s.pub_seq==a.pub_seq());
    auto pos=shadow?s.shad_pos_o:s.prim_pos_o;
    auto vel=shadow?s.shad_v_w:s.prim_v_w;
    auto mask=shadow?s.shad_acc:s.prim_acc;
    for(int i=0;i<3;++i){
      peak=std::max(peak,std::abs(pos[i]-a.pos_o()[i]));
      peakvel=std::max(peakvel,std::abs(vel[i]-a.v_w()[i]));
    }
    bad+=(mask[0]!=a.foot_accepted(0)||mask[1]!=a.foot_accepted(1));
    zupt+=a.zupt();
    if(!a.foot_accepted(0)&&!a.foot_accepted(1)){++rej; elapsed+=dt;}else elapsed=0;
    longest=std::max(longest,elapsed);
    ++cnt;
 }
 assert(cnt==17229);
 std::cout<<std::setprecision(9)<<"shadow="<<shadow<<" final xyz="<<a.pos_o().transpose()<<" max pos abs m="<<peak<<" max vel abs m/s="<<peakvel<<" mismatch="<<bad<<" zupt="<<zupt<<" both_rej="<<rej<<" max_gap_ms="<<1000*longest<<std::endl;
}
"""
b=zipfile.ZipFile(sys.argv[1]).read('eskf_1khz_2623642137056.bin')
for variant in ['original','no_geom']:
 hdr=(src/'ImuLegESKF.h').read_text()
 if variant=='no_geom':
  assert hdr.count('if (!allow[c]) continue;')==1
  hdr=hdr.replace('if (!allow[c]) continue;', '/* diagnostic only, no geometric filter */')
 with tempfile.TemporaryDirectory() as t:
  d=Path(t)
  (d/'ImuLegESKF.h').write_text(hdr)
  (d/'main.cpp').write_text(stub)
  subprocess.run([os.environ.get('CXX','c++'),'-std=c++17','-O2','-I',sys.argv[3],d/'main.cpp','-o',d/'check'],check=True)
  print(variant,flush=True)
  for k in ([0,1] if variant=='original' else [1]):
   subprocess.run([d/'check',str(k)],input=b[32:],check=True)
