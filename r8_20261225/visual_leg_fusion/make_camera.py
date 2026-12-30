"""Build a separate opt-in D455 local timestamp candidate from pinned Orin source.
Does not install, start, restart or stop any program.
"""
import argparse
import hashlib
import difflib
from pathlib import Path

BASE_SHA='e2df76e7583e524e8720ad946fb1f78b6fbde8c04bcda05379260f87b0fa775d'
CMAKE_SHA='bbf6f3df9a64d2e4bdff48fdc9d1b94b520d2bf03549b768b4d2b48e5c16da11'

def pinned(path,sha):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=sha: raise ValueError('unreviewed source '+str(path))
    return raw.decode()

def build(src):
    def edit(old,new):
        nonlocal src
        if src.count(old)!=1: raise ValueError('unexpected source fragment')
        src=src.replace(old,new)
    edit('#include <geometry_msgs/msg/transform_stamped.hpp>', '''#include "camera_clock.hpp"
#include <geometry_msgs/msg/transform_stamped.hpp>''')
    edit('    rs2::context context;', '''    const bool device_clock = node->declare_parameter<bool>("device_midpoint_clock", false, startup_only);
    if (device_clock && estimate_local) throw std::invalid_argument("choose only one local timestamp mode");
    r8::CaptureClock local_clock;
    if (device_clock) RCLCPP_INFO(node->get_logger(), "Local D455 device/UVC clock enabled. ROS timestamps unchanged.");
    rs2::context context;''')
    edit('        if (estimate_local) {','''        if (device_clock) {
            local_ns = 0;
            if (frame.supports_frame_metadata(RS2_FRAME_METADATA_BACKEND_TIMESTAMP) &&
                frame.supports_frame_metadata(RS2_FRAME_METADATA_TIME_OF_ARRIVAL) &&
                frame.supports_frame_metadata(RS2_FRAME_METADATA_FRAME_TIMESTAMP) &&
                frame.supports_frame_metadata(RS2_FRAME_METADATA_SENSOR_TIMESTAMP) &&
                frame.supports_frame_metadata(RS2_FRAME_METADATA_ACTUAL_EXPOSURE)) {
                using namespace std::chrono;
                r8::Metadata m;
                m.index = frame.get_frame_number();
                m.backend = frame.get_frame_metadata(RS2_FRAME_METADATA_BACKEND_TIMESTAMP);
                m.arrival = frame.get_frame_metadata(RS2_FRAME_METADATA_TIME_OF_ARRIVAL);
                m.device = frame.get_frame_metadata(RS2_FRAME_METADATA_FRAME_TIMESTAMP);
                m.mid = frame.get_frame_metadata(RS2_FRAME_METADATA_SENSOR_TIMESTAMP);
                m.exp = frame.get_frame_metadata(RS2_FRAME_METADATA_ACTUAL_EXPOSURE);
                m.mono = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
                m.utc = duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
                const auto fit = local_clock.update(m);
                if (!fit.reason) local_ns = fit.center + (m.utc - m.mono);
            }
            if (!local_ns) RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 2000,
                                                "D455 clock warming up or invalid. Local frame withheld.");
        } else if (estimate_local) {''')
    edit('    if (stamp <= 0) return;', '''    if (stamp <= 0) return;
    // Skip a local frame if a system clock step occurred mid-conversion.
    if (guarded && (stamp > monotonic || monotonic - stamp > 100000000LL ||
                    std::llabs(stamp - fitted_ns) > 400000LL)) return;''')
    edit('const sensor_msgs::msg::CameraInfo& info) {\n    using namespace std::chrono;',
         'const sensor_msgs::msg::CameraInfo& info, bool guarded, std::int64_t fitted_ns) {\n    using namespace std::chrono;')
    edit('        auto local_ns = capture_ns;', '        auto local_ns = capture_ns;\n        std::int64_t fitted = 0;')
    edit('if (!fit.reason) local_ns = fit.center + (m.utc - m.mono);',
         'if (!fit.reason) { fitted = fit.center; local_ns = fitted + (m.utc - m.mono); }')
    edit('publish_local_depth(local_ns, image, info);','publish_local_depth(local_ns, image, info, device_clock, fitted);')
    return src

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    old=pinned(args.source/'camera.cpp',BASE_SHA)
    new=build(old)
    cm=pinned(args.source/'CMakeLists.txt',CMAKE_SHA)
    header=Path(__file__).with_name('camera_clock.hpp').read_bytes()
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'camera.cpp').write_text(new)
    (args.out/'CMakeLists.txt').write_text(cm)
    (args.out/'camera_clock.hpp').write_bytes(header)
    patch=difflib.unified_diff(old.splitlines(True),new.splitlines(True),
                               fromfile='a/native_depth/camera.cpp',tofile='b/native_depth/camera.cpp')
    (args.out/'camera.patch').write_text(''.join(patch))
