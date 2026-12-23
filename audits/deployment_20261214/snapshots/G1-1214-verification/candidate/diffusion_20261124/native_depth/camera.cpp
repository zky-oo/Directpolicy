#include <geometry_msgs/msg/transform_stamped.hpp>
#include <image_transport/image_transport.hpp>
#include <librealsense2/rs.hpp>
#include <rclcpp/rclcpp.hpp>
#include <realsense2_camera_msgs/msg/metadata.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2_ros/static_transform_broadcaster.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
constexpr int width = 480;
constexpr int height = 270;
// Depth is sampled once. ROS can publish every capture or every second capture.
struct DepthRates {
    std::int64_t native_fps;
    std::int64_t ros_fps;

    void validate() const {
        if ((native_fps != 30 && native_fps != 60) ||
            (ros_fps != 30 && ros_fps != 60) || ros_fps > native_fps) {
            throw std::invalid_argument("Expected depth_fps/ros_depth_fps of 30/30, 60/30 or 60/60");
        }
    }

    int ros_stride(int actual_fps) const {
        return actual_fps == 60 && ros_fps == 30 ? 2 : 1;
    }
};
constexpr auto optical_frame = "camera_depth_optical_frame";
const std::filesystem::path shared_depth = "/dev/shm/g1_native_depth/frame.bin";

#pragma pack(push, 1)
struct LocalDepthHeader {
    char magic[8];
    std::uint64_t capture_ns;
    std::uint16_t width, height;
    float fx, fy, cx, cy;
};
#pragma pack(pop)
static_assert(sizeof(LocalDepthHeader) == 36);

rs2::video_stream_profile depth_profile(const rs2::depth_sensor& sensor, const rclcpp::Logger& logger,
                                       int frames_per_second) {
    std::vector<rs2::video_stream_profile> candidates;
    std::ostringstream available;
    for (const auto& stream : sensor.get_stream_profiles()) {
        const auto video = stream.as<rs2::video_stream_profile>();
        if (video && video.stream_type() == RS2_STREAM_DEPTH && video.format() == RS2_FORMAT_Z16 &&
            video.width() == width && video.height() == height) {
            candidates.push_back(video);
            if (!available.str().empty()) available << ", ";
            available << video.fps();
        }
    }
    // Preserve the original 30 Hz fallback order. For 60 Hz try 30 before 15.
    const auto preferences = frames_per_second == 60 ? std::array{60, 30, 15} : std::array{30, 15, 60};
    for (const int preferred_fps : preferences) {
        for (const auto& video : candidates) {
            if (video.fps() == preferred_fps) {
                if (preferred_fps != frames_per_second) {
                    RCLCPP_WARN(logger, "480x270 Z16 at %d FPS unavailable (available FPS: [%s]); falling back to %d FPS",
                                frames_per_second, available.str().c_str(), preferred_fps);
                }
                return video;
            }
        }
    }
    throw std::runtime_error("Camera does not support 480x270 Z16 at 30, 15, or 60 FPS");
}

sensor_msgs::msg::CameraInfo camera_info(const rs2::video_stream_profile& video) {
    const auto intrinsics = video.get_intrinsics();
    const float ppx_flip = static_cast<float>(intrinsics.width - 1) - intrinsics.ppx;
    const float ppy_flip = static_cast<float>(intrinsics.height - 1) - intrinsics.ppy;
    sensor_msgs::msg::CameraInfo info;
    info.header.frame_id = optical_frame;
    info.width = intrinsics.width;
    info.height = intrinsics.height;
    const bool fisheye = intrinsics.model == RS2_DISTORTION_KANNALA_BRANDT4;
    info.distortion_model = fisheye ? "equidistant" : "plumb_bob";
    info.d.assign(intrinsics.coeffs, intrinsics.coeffs + (fisheye ? 4 : 5));
    info.k = {intrinsics.fx, 0, ppx_flip, 0, intrinsics.fy, ppy_flip, 0, 0, 1};
    info.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    info.p = {intrinsics.fx, 0, ppx_flip, 0, 0, intrinsics.fy, ppy_flip, 0, 0, 0, 1, 0};
    return info;
}

void publish_static_frames(tf2_ros::StaticTransformBroadcaster& broadcaster, const rclcpp::Time& time) {
    geometry_msgs::msg::TransformStamped depth, optical;
    depth.header.stamp = optical.header.stamp = time;
    depth.header.frame_id = "camera_link";
    depth.child_frame_id = optical.header.frame_id = "camera_depth_frame";
    depth.transform.rotation.w = 1;
    optical.child_frame_id = optical_frame;
    optical.transform.rotation.x = -.5;
    optical.transform.rotation.y = .5;
    optical.transform.rotation.z = -.5;
    optical.transform.rotation.w = .5;
    broadcaster.sendTransform({depth, optical});
}

void copy_depth(const rs2::depth_frame& frame, sensor_msgs::msg::Image& image) {
    const auto* raw = static_cast<const std::uint8_t*>(frame.get_data());
    const auto source_stride = frame.get_stride_in_bytes();
    const auto millimetres_per_unit = frame.get_units() * 1000.0;
    const bool convert_units = std::abs(millimetres_per_unit - 1.0) >= 1e-6;
    for (int row = 0; row < height; ++row) {
        auto* target = image.data.data() + row * image.step;
        const auto* source = raw + (height - 1 - row) * source_stride;
        for (int col = 0; col < width; ++col) {
            const auto* pixel = source + (width - 1 - col) * sizeof(std::uint16_t);
            const auto value = static_cast<std::uint16_t>(pixel[0] | (pixel[1] << 8));
            const auto mm = convert_units
                ? static_cast<std::uint16_t>(std::min(65535L, std::lround(value * millimetres_per_unit)))
                : value;
            target[2 * col] = mm & 0xff;
            target[2 * col + 1] = mm >> 8;
        }
    }
}

// Opt-in estimate only. Some backends report wall time in ms, others in us.
// Never replace a delayed original with the current time or mix clock modes.
std::int64_t estimate_capture_ns(std::int64_t backend, std::int64_t arrival,
                                 std::int64_t exposure_us, std::int64_t global_ns,
                                 std::int64_t wall_ns) {
    const auto epoch = [](std::int64_t v) -> std::int64_t {
        if (v >= 1000000000000LL && v < 4000000000000LL) return v * 1000000LL;
        if (v >= 1000000000000000LL && v < 4000000000000000LL) return v * 1000LL;
        return 0;
    };
    const auto b = epoch(backend);
    const auto a = epoch(arrival);
    if (!a || !b || exposure_us <= 0 || exposure_us > 66500 ||
        b > a + 1000000LL || a - b > 30000000LL || a > wall_ns ||
        wall_ns - a > 50000000LL || global_ns <= wall_ns - 100000000LL ||
        global_ns >= wall_ns + 100000000LL) return 0;
    // Driver timestamp approximates readout start. Optical offset still needs calibration.
    const auto estimate = b - exposure_us * 500LL;
    if (estimate > wall_ns || wall_ns - estimate >= 100000000LL) return 0;
    return estimate;
}

void publish_local_depth(std::int64_t capture_ns, const sensor_msgs::msg::Image& image,
                         const sensor_msgs::msg::CameraInfo& info) {
    using namespace std::chrono;
    const auto monotonic = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
    const auto realtime = duration_cast<nanoseconds>(system_clock::now().time_since_epoch()).count();
    const auto stamp = monotonic - (realtime - capture_ns);
    if (stamp <= 0) return;
    const LocalDepthHeader header{{'G','1','D','P','D','E','P','1'}, static_cast<std::uint64_t>(stamp),
                                  width, height, static_cast<float>(info.k[0]), static_cast<float>(info.k[4]),
                                  static_cast<float>(info.k[2]), static_cast<float>(info.k[5])};
    const auto pending = shared_depth.parent_path() / "frame.pending";
    auto* file = std::fopen(pending.c_str(), "wb");
    if (!file) throw std::runtime_error("Cannot open shared depth frame for writing");
    const bool written = std::fwrite(&header, sizeof(header), 1, file) == 1 &&
                         std::fwrite(image.data.data(), image.data.size(), 1, file) == 1;
    const auto close_result = std::fclose(file);
    if (!written || close_result != 0) throw std::runtime_error("Cannot write shared depth frame");
    std::filesystem::rename(pending, shared_depth);
}

void publish_metadata(const rs2::frame& frame, const std_msgs::msg::Header& header,
                      rclcpp::Publisher<realsense2_camera_msgs::msg::Metadata>& publisher) {
    realsense2_camera_msgs::msg::Metadata metadata;
    metadata.header = header;
    std::ostringstream json;
    json << std::setprecision(15) << "{\"clock_domain\":\"global_time\",\"frame_number\":"
         << frame.get_frame_number() << ",\"frame_timestamp\":" << frame.get_timestamp();
    const std::pair<rs2_frame_metadata_value, const char*> fields[] = {
        {RS2_FRAME_METADATA_TIME_OF_ARRIVAL, "time_of_arrival"},
        {RS2_FRAME_METADATA_BACKEND_TIMESTAMP, "backend_timestamp"},
        {RS2_FRAME_METADATA_ACTUAL_EXPOSURE, "actual_exposure"},
        {RS2_FRAME_METADATA_ACTUAL_FPS, "actual_fps"},
    };
    for (const auto& [key, name] : fields) {
        if (frame.supports_frame_metadata(key)) json << ",\"" << name << "\":" << frame.get_frame_metadata(key);
    }
    json << '}';
    metadata.json_data = json.str();
    publisher.publish(metadata);
}

void run(const std::shared_ptr<rclcpp::Node>& node) {
    rcl_interfaces::msg::ParameterDescriptor startup_only;
    startup_only.read_only = true;
    const DepthRates rates{
        node->declare_parameter<std::int64_t>("depth_fps", 30, startup_only),
        node->declare_parameter<std::int64_t>("ros_depth_fps", 30, startup_only)};
    rates.validate();
    const bool estimate_local = node->declare_parameter<bool>("estimate_native_exposure_time", false, startup_only);
    if (estimate_local) RCLCPP_WARN(node->get_logger(), "Experimental local UVC exposure time estimate. ROS stamps unchanged.");
    rs2::context context;
    const auto devices = context.query_devices();
    if (devices.size() != 1) throw std::runtime_error("Expected one RealSense depth camera");
    auto sensor = devices.front().first<rs2::depth_sensor>();
    const auto video = depth_profile(sensor, node->get_logger(), static_cast<int>(rates.native_fps));
    const int actual_fps = video.fps();
    const int ros_stride = rates.ros_stride(actual_fps);
    const int ros_fps = actual_fps / ros_stride;
    sensor.set_option(RS2_OPTION_GLOBAL_TIME_ENABLED, 1);
    sensor.set_option(RS2_OPTION_FRAMES_QUEUE_SIZE, 1);
    rs2::frame_queue latest(1);
    auto camera = image_transport::create_camera_publisher(node.get(), "/camera/camera/depth/image_rect_raw",
                                                            rclcpp::SensorDataQoS().keep_last(1).get_rmw_qos_profile());
    const auto metadata = node->create_publisher<realsense2_camera_msgs::msg::Metadata>(
        "/camera/camera/depth/metadata", rclcpp::SensorDataQoS().keep_last(1));
    tf2_ros::StaticTransformBroadcaster transforms(node);
    publish_static_frames(transforms, node->now());

    auto info = camera_info(video);
    std::filesystem::create_directory(shared_depth.parent_path());
    sensor_msgs::msg::Image image;
    image.header.frame_id = optical_frame;
    image.width = width;
    image.height = height;
    image.encoding = "16UC1";
    image.is_bigendian = false;
    image.step = width * sizeof(std::uint16_t);
    image.data.resize(image.step * height);

    sensor.open(video);
    sensor.start(latest);
    RCLCPP_INFO(node->get_logger(), "Direct RealSense depth %dx%d, %d FPS local and %d FPS ROS (180-deg rotated)",
                width, height, actual_fps, ros_fps);
    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    bool publish_ros = true;
    while (rclcpp::ok()) {
        rs2::frame entry;
        if (!latest.try_wait_for_frame(&entry, 1500)) {
            if (!rclcpp::ok()) break;
            throw std::runtime_error("RealSense stopped producing depth frames");
        }
        const auto frame = entry.as<rs2::depth_frame>();
        if (!frame || frame.get_frame_timestamp_domain() != RS2_TIMESTAMP_DOMAIN_GLOBAL_TIME) continue;
        const auto capture_ns = static_cast<std::int64_t>(std::llround(frame.get_timestamp() * 1e6));
        image.header.stamp = rclcpp::Time(capture_ns, RCL_SYSTEM_TIME);
        info.header.stamp = image.header.stamp;
        copy_depth(frame, image);
        if (!rclcpp::ok()) break;
        auto local_ns = capture_ns;
        if (estimate_local) {
            local_ns = 0;
            if (frame.supports_frame_metadata(RS2_FRAME_METADATA_BACKEND_TIMESTAMP) &&
                frame.supports_frame_metadata(RS2_FRAME_METADATA_TIME_OF_ARRIVAL) &&
                frame.supports_frame_metadata(RS2_FRAME_METADATA_ACTUAL_EXPOSURE)) {
                const auto backend = frame.get_frame_metadata(RS2_FRAME_METADATA_BACKEND_TIMESTAMP);
                const auto arrival = frame.get_frame_metadata(RS2_FRAME_METADATA_TIME_OF_ARRIVAL);
                const auto exposure = frame.get_frame_metadata(RS2_FRAME_METADATA_ACTUAL_EXPOSURE);
                const auto wall = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                local_ns = estimate_capture_ns(backend, arrival, exposure, capture_ns, wall);
            }
            if (!local_ns) RCLCPP_WARN_THROTTLE(node->get_logger(), *node->get_clock(), 2000,
                                               "Invalid UVC time or exposure. Skipping local depth.");
        }
        if (local_ns > 0) publish_local_depth(local_ns, image, info);
        if (publish_ros) {
            camera.publish(image, info);
            if (metadata->get_subscription_count()) publish_metadata(frame, image.header, *metadata);
        }
        if (ros_stride == 2) publish_ros = !publish_ros;
        executor.spin_some(std::chrono::milliseconds(1));
    }
    sensor.stop();
    sensor.close();
}
}  // namespace

int main(int argc, char** argv) {
    rclcpp::init(argc, argv);
    auto node = std::make_shared<rclcpp::Node>("camera", "/camera");
    try {
        run(node);
    } catch (const std::exception& error) {
        if (!rclcpp::ok()) return 0;
        RCLCPP_ERROR(node->get_logger(), "%s", error.what());
        rclcpp::shutdown();
        return 1;
    }
    if (rclcpp::ok()) rclcpp::shutdown();
    return 0;
}
