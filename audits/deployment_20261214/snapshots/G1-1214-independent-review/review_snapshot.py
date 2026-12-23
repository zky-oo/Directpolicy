"""Stress the actual run() snapshot code with a competing producer. No hardware or policy."""
import sys,subprocess,tempfile,os
from pathlib import Path
code=(Path(sys.argv[1])/'State_Diffusion.cpp').read_text()
run=code.split("void State_Diffusion::run() {")[1]
initial=code.split('void State_Diffusion::enter() {')[1].split('State_Diffusion::~')[0]
assert 'lock(lowstate->mutex_)' in initial and 'lock(lowstate->mutex_)' in run
assert 'lowstate->' not in run.split('diffusion::Input in{};')[1]
assert 'lowstate->' not in initial.split('const auto& standing=')[1]
assert code.index('trace_thread_ = std::thread')>code.index('registered_checks.emplace_back')
stub="""
#include <array>
#include <mutex>
#include <cassert>
#include <iostream>
#include <thread>
#include <atomic>
#include <cmath>
namespace diffusion { int now(){return 0;} }
struct Motor {float v=0; float q()const{return v;} float dq()const{return -v;}};
struct Source {
 std::mutex mutex_;
 bool isTimeout(){return false;}
 struct Frame {
  std::array<float,4> a{};
  std::array<float,3> b{};
  std::array<Motor,29> m{};
  const auto& imu_state()const{return *this;}
  const auto& quaternion()const{return a;}
  const auto& gyroscope()const{return b;}
  const auto& accelerometer()const{return b;}
  const auto& motor_state()const{return m;}
 } msg_;
 struct Joy {float ly()const{return 0;}float rx()const{return 0;}} joystick;
} source;
int main(){
 auto lowstate=&source;
 std::array<float,29> signs_{}; std::array<int,29> motor_slot_{};
 for(int i=0;i<29;++i){signs_[i]=(i%2)?-1:1; motor_slot_[i]=28-i;}
 std::atomic<bool> done(false),ready(false);
 std::thread producer([&](){
   for(int n=1;!done;++n) {
    std::lock_guard<std::mutex> lk(source.mutex_); float f=n%900000;
    source.msg_.a.fill(f); source.msg_.b.fill(f);
    for(int i=0;i<29;i++)source.msg_.m[i].v=f+i;
    ready=true;
   }
 });
 while(!ready) std::this_thread::yield();
 float prev=-1;
 int changed=0;
 for(int step=0;step<100000;step++){
"""+run.split('if(timed_out)')[0]+"""
  float f=quat[0];
  changed+=(prev!=f);
  prev=f;
  for(auto x:quat)assert(x==f);
  for(auto x:gyro)assert(x==f);
  for(auto x:accel)assert(x==f);
  for(int i=0;i<29;i++){
   assert(q_snap[i]==signs_[i]*(f+motor_slot_[i]));
   assert(dq_snap[i]==-q_snap[i]);
  }
 }
 done=true;producer.join();assert(changed>1);
 std::cout<<"100000 synthetic snapshots PASS, "<<changed<<" distinct transitions"<<std::endl;
}
"""
with tempfile.TemporaryDirectory() as d:
 exe=Path(d)/'test'
 subprocess.run([os.environ.get('CXX','c++'),'-pthread','-std=c++17','-O2','-x','c++','-','-o',exe],input=stub,text=True,check=True)
 subprocess.run([exe],check=True,timeout=20)
