"""Offline C++ tests of the optional clock estimate. No camera, ROS or motor access."""
from pathlib import Path
import subprocess, tempfile
code=(Path(__file__).parent/'candidate/diffusion_20261124/native_depth/camera.cpp').read_text()
function=code[code.index('std::int64_t estimate_capture_ns'):code.index('void publish_local_depth(')]
with tempfile.TemporaryDirectory() as tmp:
    binary=Path(tmp)/'test'
    subprocess.run(['c++','-x','c++','-std=c++17','-o',str(binary),'-'],check=True,text=True,input='#include <cassert>\n#include <cstdint>\n'+function+"""
int main() {
    constexpr int64_t b=1797247510789LL, a=b+6, w=(a+2)*1000000LL;
    constexpr int64_t e=31979, g=w+50000000;
    const auto want=b*1000000LL-e*500;
    assert(estimate_capture_ns(b,a,e,g,w)==want);
    assert(estimate_capture_ns(b*1000,a,e,g,w)==want);
    assert(estimate_capture_ns(b,a*1000,e,g,w)==want);
    assert(!estimate_capture_ns(b,a,0,g,w));
    assert(!estimate_capture_ns(b,a,-1,g,w));
    assert(!estimate_capture_ns(0,a,e,g,w));
    assert(!estimate_capture_ns(b,0,e,g,w));
    assert(!estimate_capture_ns(4321,a,e,g,w));
    assert(!estimate_capture_ns(b,a,e,w-100000000LL,w));
    assert(!estimate_capture_ns(b,a,e,w+100000000LL,w));
    assert(!estimate_capture_ns(b,a,e,g,w+60000000));
    assert(!estimate_capture_ns(b,a,e,g,w-3000000));
    assert(!estimate_capture_ns(a+4,a,e,g,w));
    assert(!estimate_capture_ns(a-35,a,e,g,w));
}
""")
    subprocess.run([str(binary)],check=True)
print('Timestamp units, missing metadata, exposure, stale and skew checks PASS')
