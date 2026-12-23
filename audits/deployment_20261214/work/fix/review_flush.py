"""Compile only the candidate's trace methods in mock FSM/IPC. No device or controller."""
import os,struct,subprocess,sys,tempfile
from pathlib import Path
src=Path(sys.argv[1])
h=(src/'State_Diffusion.h').read_text()
c=(src/'State_Diffusion.cpp').read_text()
ctor=c[c.index('State_Diffusion::State_Diffusion'):c.index('void State_Diffusion::enter')]
print('worker after validation',ctor.index('std::thread(')>ctor.rindex('registered_checks'))
stub='''
#include <algorithm>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <cstdlib>
#include <cstdio>
#include <unistd.h>
#include <string>
#include <cassert>
#include <iostream>
auto mocked_space(const std::filesystem::path& p,std::error_code& ec){
 auto sp=std::filesystem::space(p,ec);
 if(const char* val=std::getenv("FAKE_BYTES")) sp.available=std::stoull(val);
 return sp;
}
namespace spdlog {
template<class... T> void info(T...) {}
template<class... T> void warn(T...) {}
}
namespace diffusion {
constexpr auto input="mock_input", odom_path="mock_od", odom_cum_path="mock_c";
}
struct ImuLegESKF {};
struct FSMState { virtual void run(){} virtual void exit(){} virtual void enter(){} };
'''
stub+=h[h.index('#include <array>'):h.index('REGISTER_FSM')].replace('private:', 'public:')
stub+=c[c.index('constexpr float yaw_release_rate'):c.index('float limitYawRelease')]
stub+=c[c.index('State_Diffusion::~'):c.index('void State_Diffusion::returnToStand')]
stub+="""
State_Diffusion::State_Diffusion(int,std::string) {
    trace_buf_.resize(7);
    flush_buf_.resize(7);
    trace_thread_ = std::thread(&State_Diffusion::traceWorker, this);
}
void State_Diffusion::run(){}
void State_Diffusion::enter(){}
void samples(State_Diffusion& s,int session,int n) {
    s.active_=true; s.session_=session;
    for(int j=0;j<n;++j) {
        auto& d=s.trace_buf_[s.trace_head_];
        d.stamp_ns=session*100+j;
        s.trace_head_=(s.trace_head_+1)%7;
        if(s.trace_count_<7) ++s.trace_count_;
    }
}
int main(int argc,char** argv){
    if(argc>1){
        State_Diffusion s(0,"another_session"); samples(s,std::stoi(argv[1]),3); return 0;
    }
    {State_Diffusion s(0,"test");}
    {State_Diffusion s(0,"test"); samples(s,111,11); s.exit(); samples(s,222,4);}
    {State_Diffusion s(0,"test"); samples(s,333,7); s.exit();}
}
"""
assert stub.count("std::filesystem::space(diag_dir, sp_ec)")==1
stub=stub.replace("std::filesystem::space(diag_dir, sp_ec)", "mocked_space(diag_dir, sp_ec)")
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp)
 (d/'test.cpp').write_text(stub)
 subprocess.run(['c++','-std=c++17','-pthread','test.cpp','-o','test'],cwd=d,check=True,timeout=30)
 for diff in [-1,0,1]:
  root=d/("limit"+str(diff))
  root.mkdir()
  n=(512<<20)+32+3*252+diff
  subprocess.run([d/'test','444'],cwd=root,env=dict(os.environ,HOME=str(root),FAKE_BYTES=str(n)),check=True,timeout=5)
  assert (root/'.local/state/g1_diffusion_diagnostics/eskf_1khz_444.bin').is_file()==(diff>=0)
 print('512 MiB free after write, mocked space boundary +/-1 byte PASS')
 for rep in range(10):
  root=d/str(rep)
  root.mkdir()
  subprocess.run([d/'test'],cwd=root,env=dict(os.environ,HOME=str(root)),check=True,timeout=5)
  a=root/'.local/state/g1_diffusion_diagnostics'
  assert not list(a.glob('*.tmp'))
  for sess,n in [(111,11),(222,4),(333,7)]:
   f=a/('eskf_1khz_%d.bin'%sess)
   b=f.read_bytes()
   assert struct.unpack('<8sIIQQ',b[:32])==(b'G1ESKF1K',1,252,sess,min(n,7))
   assert len(b)==32+252*min(n,7)
   assert [struct.unpack_from('<Q',b,i)[0] for i in range(32,len(b),252)]==[sess*100+i for i in range(max(n-7,0),n)]
  assert (a/'latest_eskf_1khz.bin').resolve()==f.resolve()
  sentinel=a/'eskf_1khz_999.bin'
  sentinel.write_bytes(b'prior')
  for i in range(401,408):
   subprocess.run([d/'test',str(i)],cwd=root,env=dict(os.environ,HOME=str(root)),check=True,timeout=5)
  assert sentinel.read_bytes()==b'prior'
  assert {p.name for p in a.glob('eskf_1khz_*.bin')}=={sentinel.name}|{'eskf_1khz_%d.bin'%i for i in range(403,408)}
  assert (a/'latest_eskf_1khz.bin').resolve()==(a/'eskf_1khz_407.bin').resolve()
 print('10/10 mock async exit, wrapped buffer, pending+active shutdown, latest, header, cross-process rotation + prior sentinel PASS')
