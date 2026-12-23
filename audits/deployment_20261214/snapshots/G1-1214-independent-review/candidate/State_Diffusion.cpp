#include "State_Diffusion.h"
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <unistd.h>

namespace {
constexpr float yaw_release_rate = 0.6f;  // rad/s²
constexpr uint64_t max_action_depth_age_ns = 120'000'000;
constexpr size_t kTraceCapacity = 120000;
constexpr uint64_t kMinTraceFreeBytes = 512ULL << 20;
constexpr size_t kMaxSessionTraceFiles = 5;

// Keep the 50 Hz grid across normal 1 kHz tick jitter. After a stall
// start a new grid instead of sending compressed catch-up requests.
constexpr uint64_t nextInputDeadline(uint64_t now, uint64_t due) {
    constexpr uint64_t period = 20'000'000;
    constexpr uint64_t tick = 1'000'000;
    return (due && now >= due && now - due <= tick ? due : now) + period;
}

#pragma pack(push, 1)
struct EskfTraceHeader {
    char magic[8];
    uint32_t version;
    uint32_t sample_bytes;
    uint64_t session_ns;
    uint64_t count;
};
#pragma pack(pop)
static_assert(sizeof(EskfTraceHeader) == 32);

float limitYawRelease(float previous, float requested, float dt) {
    if (previous * requested < 0.f || std::abs(requested) >= std::abs(previous))
        return requested;
    const float magnitude = std::max(std::abs(requested), std::abs(previous) - yaw_release_rate * dt);
    return std::copysign(magnitude, previous);
}
}

State_Diffusion::State_Diffusion(int id,std::string name):FSMState(id,name) {
    shadow_eskf_.setVariant(ImuLegESKF::Variant::kB3GeomC10);
    trace_buf_.resize(kTraceCapacity);
    flush_buf_.resize(kTraceCapacity);

    const auto contract=YAML::LoadFile("diffusion_20261124/contract.json");
    const auto names=contract["joint_names"].as<std::vector<std::string>>();
    const auto mapping=contract["hardware_joint_map"];
    if (names.size()!=29 || !mapping.IsSequence() || mapping.size()!=29)
        throw std::runtime_error("Expected 29 named diffusion joints");
    auto set=[&](std::array<float,29>& dst,const char* key) {
        const auto x=contract[key].as<std::vector<float>>();
        if(x.size()!=29) throw std::runtime_error("Invalid diffusion joint configuration");
        std::copy(x.begin(),x.end(),dst.begin());
    };
    set(kp_,"pd_kp"); set(kd_,"pd_kd"); set(effort_,"effort_limits_Nm");
    const auto bounds=contract["hard_joint_limits"].as<std::vector<std::vector<float>>>();
    if(bounds.size()!=29) throw std::runtime_error("Expected 29 joint bounds");
    std::array<bool,29> used{};
    for(size_t k=0;k<29;++k) {
        const auto joint=mapping[k];
        const int slot=joint["sdk_index"].as<int>();
        const float sign=joint["sign"].as<float>();
        if(joint["name"].as<std::string>()!=names[k] || slot<0 || slot>=29 ||
           used[slot] || std::abs(sign)!=1.f)
            throw std::runtime_error("Invalid diffusion hardware joint mapping");
        used[slot]=true;
        motor_slot_[k]=slot;
        signs_[k]=sign;
    }
    for(size_t i=0;i<29;++i) {
        if(bounds[i].size()!=2 || kp_[i]<=0 || kd_[i]<0 || effort_[i]<=0)
            throw std::runtime_error("Invalid PD contract");
        lo_[i]=bounds[i][0]+0.025f; hi_[i]=bounds[i][1]-0.025f;
        if(!(lo_[i]<hi_[i])) throw std::runtime_error("Invalid trained joint limits");
    }
    const int passive_state=FSMStringMap.right.at("Passive");
    std::stable_partition(registered_checks.begin(),registered_checks.end(),
        [passive_state](const auto& transition){return transition.second==passive_state;});
    registered_checks.insert(registered_checks.begin(),{[this](){return passive_;},passive_state});
    registered_checks.emplace_back([this](){return fallback_;},FSMStringMap.right.at("FixStand"));
    trace_thread_ = std::thread(&State_Diffusion::traceWorker, this);
}

void State_Diffusion::enter() {
    session_=diffusion::now();
    last_input_=response_=response_depth_=first_response_=0;
    next_input_ns_=0;
    last_eskf_ns_=session_;
    yaw_command_=0.f;
    last_cmd_.fill(0.f);
    fallback_=false;
    passive_=false;
    active_=true;
    trace_head_=0;
    trace_count_=0;
    trace_step_=0;
    odom_write_fail_=0;
    std::array<float,29> q_init{}, dq_init{};
    std::array<float,4> quat_init{};
    std::array<float,3> accel_init{};
    {
        std::lock_guard<std::mutex> lock(lowstate->mutex_);
        const auto& imu=lowstate->msg_.imu_state();
        const auto& iq=imu.quaternion();
        const auto& ia=imu.accelerometer();
        for(size_t j=0;j<4;++j) quat_init[j]=iq[j];
        for(size_t j=0;j<3;++j) accel_init[j]=ia[j];
        const auto& ms=lowstate->msg_.motor_state();
        for(size_t i=0;i<29;++i) {
            const auto& measurement=ms[motor_slot_[i]];
            q_init[i]=measurement.q()*signs_[i];
            dq_init[i]=measurement.dq()*signs_[i];
        }
    }
    for(size_t i=0;i<29;++i) {
        const auto& standing=lowcmd->msg_.motor_cmd()[motor_slot_[i]];
        const float q=q_init[i];
        const float held_q=standing.q()*signs_[i];
        if(!std::isfinite(q) || !std::isfinite(held_q) ||
           !std::isfinite(standing.kp()) || standing.kp()<0.f ||
           !std::isfinite(standing.kd()) || standing.kd()<0.f) {
            passive_=true;
        }
        target_[i]=q;
        desired_[i]=sent_[i]=initial_[i]=held_q;
        initial_kp_[i]=standing.kp();
        initial_kd_[i]=standing.kd();
    }
    eskf_.reset(quat_init.data(), accel_init.data(), q_init.data(), dq_init.data());
    shadow_eskf_.reset(quat_init.data(), accel_init.data(), q_init.data(), dq_init.data());
    spdlog::info("Diffusion latched after R1+Y with yaw release limited to {:.1f} rad/s^2 (shadow kB3GeomC10 + 1kHz trace active)", yaw_release_rate);
}

State_Diffusion::~State_Diffusion() {
    if (active_) {
        active_ = false;
        std::remove(diffusion::input);
        std::remove(diffusion::odom_path);
        std::remove(diffusion::odom_cum_path);
    }
    {
        std::unique_lock<std::mutex> lk(trace_mu_);
        trace_cv_.wait(lk, [this] { return !trace_pending_; });
        trace_stop_ = true;
    }
    trace_cv_.notify_one();
    if (trace_thread_.joinable()) trace_thread_.join();
    if (trace_count_ > 0) {
        const size_t cnt = trace_count_;
        const size_t hd = trace_head_;
        trace_count_ = 0;
        trace_head_ = 0;
        writeTraceBuffer(trace_buf_, cnt, hd, session_, odom_write_fail_, "shutdown");
    }
}

void State_Diffusion::exit() {
    active_ = false;
    std::remove(diffusion::input);
    std::remove(diffusion::odom_path);
    std::remove(diffusion::odom_cum_path);
    if (trace_count_ == 0) return;

    std::unique_lock<std::mutex> lk(trace_mu_, std::try_to_lock);
    if (!lk.owns_lock() || trace_pending_) {
        spdlog::warn("Skipping async 1kHz ESKF trace handoff ({} samples): previous flush busy", trace_count_);
        trace_head_ = 0;
        trace_count_ = 0;
        return;
    }
    trace_buf_.swap(flush_buf_);
    flush_count_ = trace_count_;
    flush_head_ = trace_head_;
    flush_session_ = session_;
    flush_odom_fail_ = odom_write_fail_;
    trace_head_ = 0;
    trace_count_ = 0;
    trace_pending_ = true;
    lk.unlock();
    trace_cv_.notify_one();
}

void State_Diffusion::traceWorker() {
    while (true) {
        size_t cnt = 0, hd = 0;
        uint64_t sess = 0;
        uint32_t ofail = 0;
        {
            std::unique_lock<std::mutex> lk(trace_mu_);
            trace_cv_.wait(lk, [this] { return trace_pending_ || trace_stop_; });
            if (trace_stop_ && !trace_pending_) break;
            cnt = flush_count_;
            hd = flush_head_;
            sess = flush_session_;
            ofail = flush_odom_fail_;
        }
        writeTraceBuffer(flush_buf_, cnt, hd, sess, ofail, "exit");
        {
            std::lock_guard<std::mutex> lk(trace_mu_);
            trace_pending_ = false;
        }
        trace_cv_.notify_all();
    }
}

void State_Diffusion::writeTraceBuffer(const std::vector<EskfTraceSample>& buf,
                                         size_t count, size_t head, uint64_t session,
                                         uint32_t odom_fail, const char* reason) {
    if (count == 0 || buf.empty()) return;
    try {
        const char* home = std::getenv("HOME");
        const std::filesystem::path diag_dir =
            std::filesystem::path(home ? home : "/home/unitree") / ".local/state/g1_diffusion_diagnostics";
        std::filesystem::create_directories(diag_dir);
        const uint64_t needed =
            sizeof(EskfTraceHeader) + static_cast<uint64_t>(count) * sizeof(EskfTraceSample);
        std::error_code sp_ec;
        const auto sp = std::filesystem::space(diag_dir, sp_ec);
        if (!sp_ec && (sp.available <= needed || (sp.available - needed) < kMinTraceFreeBytes)) {
            spdlog::warn("Skipping 1kHz ESKF trace ({}): low free space after {} MiB write ({} MiB free)",
                         reason ? reason : "unknown", (needed >> 20) + 1, sp.available >> 20);
            return;
        }
        const std::string fname = "eskf_1khz_" + std::to_string(session) + ".bin";
        const std::filesystem::path final_path = diag_dir / fname;
        const std::filesystem::path tmp_path = diag_dir / (fname + ".tmp");

        EskfTraceHeader hdr{};
        std::memcpy(hdr.magic, "G1ESKF1K", 8);
        hdr.version = 1;
        hdr.sample_bytes = sizeof(EskfTraceSample);
        hdr.session_ns = session;
        hdr.count = count;

        std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        const size_t cap = buf.size();
        const size_t start = (count < cap) ? 0 : head;
        const size_t first_chunk = std::min(count, cap - start);
        out.write(reinterpret_cast<const char*>(buf.data() + start),
                  static_cast<std::streamsize>(first_chunk * sizeof(EskfTraceSample)));
        if (first_chunk < count) {
            out.write(reinterpret_cast<const char*>(buf.data()),
                      static_cast<std::streamsize>((count - first_chunk) * sizeof(EskfTraceSample)));
        }
        out.close();
        if (out && std::rename(tmp_path.c_str(), final_path.c_str()) == 0) {
            const std::filesystem::path link_path = diag_dir / "latest_eskf_1khz.bin";
            const std::filesystem::path link_tmp = diag_dir / "latest_eskf_1khz.bin.tmp";
            std::remove(link_tmp.c_str());
            if (::symlink(fname.c_str(), link_tmp.c_str()) == 0) {
                std::rename(link_tmp.c_str(), link_path.c_str());
            }
            // Cross-process ring index tracking only files created by this feature; user traces untouched.
            const std::filesystem::path ring_path = diag_dir / "eskf_1khz_ring_v1.txt";
            const std::filesystem::path ring_tmp = diag_dir / "eskf_1khz_ring_v1.txt.tmp";
            auto is_trace_name = [](const std::string& n) -> bool {
                if (n.size() <= 14 || n.rfind("eskf_1khz_", 0) != 0 || n.substr(n.size() - 4) != ".bin") return false;
                for (size_t k = 10; k < n.size() - 4; ++k) {
                    if (!std::isdigit(static_cast<unsigned char>(n[k]))) return false;
                }
                return true;
            };
            std::vector<std::string> ring;
            {
                std::ifstream rin(ring_path);
                std::string line;
                while (std::getline(rin, line)) {
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (is_trace_name(line) && line != fname &&
                        std::find(ring.begin(), ring.end(), line) == ring.end()) {
                        std::error_code ex_ec;
                        if (std::filesystem::exists(diag_dir / line, ex_ec)) ring.push_back(line);
                    }
                }
            }
            ring.push_back(fname);
            while (ring.size() > kMaxSessionTraceFiles) {
                std::error_code rm_ec;
                std::filesystem::remove(diag_dir / ring.front(), rm_ec);
                ring.erase(ring.begin());
            }
            {
                std::ofstream rout(ring_tmp, std::ios::trunc);
                for (const auto& entry : ring) rout << entry << '\n';
                rout.close();
                if (rout) std::rename(ring_tmp.c_str(), ring_path.c_str());
                else std::remove(ring_tmp.c_str());
            }
            double sum_p = 0.0, max_p = 0.0, sum_s = 0.0, max_s = 0.0;
            for (size_t idx = 0; idx < count; ++idx) {
                const auto& smp = buf[(start + idx) % cap];
                sum_p += smp.prim_us; max_p = std::max(max_p, static_cast<double>(smp.prim_us));
                sum_s += smp.shad_us; max_s = std::max(max_s, static_cast<double>(smp.shad_us));
            }
            spdlog::info("Flushed {} 1kHz ESKF trace samples ({}) -> {} (prim avg={:.1f}/max={:.1f}us, shad avg={:.1f}/max={:.1f}us, odom_fail={})",
                         count, reason ? reason : "unknown", final_path.string(),
                         sum_p / count, max_p, sum_s / count, max_s, odom_fail);
        } else {
            spdlog::warn("Failed writing 1kHz ESKF trace ({}) {}", reason ? reason : "unknown", final_path.string());
            std::remove(tmp_path.c_str());
        }
    } catch (const std::exception& e) {
        spdlog::warn("Exception flushing 1kHz ESKF trace ({}): {}", reason ? reason : "unknown", e.what());
    }
}

void State_Diffusion::returnToStand(const char* reason) {
    if(fallback_) return;
    fallback_=true;
    const auto now=diffusion::now();
    spdlog::warn("Diffusion -> FixStand: {}; entered {:.1f} ms ago, last output age {:.1f} ms",
                 reason,(now-session_)*1e-6,response_?(now-response_)*1e-6:-1.);
}

void State_Diffusion::run() {
    const auto t=diffusion::now();
    bool timed_out=false;
    std::array<float,4> quat{};
    std::array<float,3> gyro{}, accel{};
    std::array<float,29> q_snap{}, dq_snap{};
    float joy_ly=0.f, joy_rx=0.f;
    {
        std::lock_guard<std::mutex> lock(lowstate->mutex_);
        timed_out=lowstate->isTimeout();
        const auto& imu=lowstate->msg_.imu_state();
        const auto& iq=imu.quaternion();
        const auto& ig=imu.gyroscope();
        const auto& ia=imu.accelerometer();
        for(size_t j=0;j<4;++j) quat[j]=iq[j];
        for(size_t j=0;j<3;++j) {
            gyro[j]=ig[j];
            accel[j]=ia[j];
        }
        const auto& ms=lowstate->msg_.motor_state();
        for(size_t i=0;i<29;++i) {
            const auto& m=ms[motor_slot_[i]];
            q_snap[i]=m.q()*signs_[i];
            dq_snap[i]=m.dq()*signs_[i];
        }
        joy_ly=lowstate->joystick.ly();
        joy_rx=lowstate->joystick.rx();
    }
    if(timed_out) passive_=true;

    diffusion::Input in{};
    std::memcpy(in.magic,"G1DPIN01",8);
    in.token=session_;
    in.stamp=t;
    for(size_t j=0;j<4;++j) { in.values[87+j]=quat[j]; if(!std::isfinite(quat[j])) passive_=true; }
    for(size_t j=0;j<3;++j) { in.values[91+j]=gyro[j]; if(!std::isfinite(gyro[j])||std::abs(gyro[j])>6.f) passive_=true; }
    if(2.f*(quat[1]*quat[1]+quat[2]*quat[2])>0.25f) passive_=true;
    for(size_t i=0;i<29;++i) {
        const float q=q_snap[i], dq=dq_snap[i];
        if(!std::isfinite(q)||!std::isfinite(dq)||std::abs(dq)>18.f||q<lo_[i]-.075f||q>hi_[i]+.075f)
            passive_=true;
        in.values[i]=q; in.values[29+i]=dq; in.values[58+i]=desired_[i];
    }

    const double dt_eskf=(last_eskf_ns_>0 && t>last_eskf_ns_)
        ? std::clamp(static_cast<double>(t-last_eskf_ns_)*1e-9, 1e-4, 0.02)
        : 0.001;
    last_eskf_ns_=t;

    const auto t_p0 = diffusion::now();
    eskf_.step(quat.data(), gyro.data(), accel.data(), &in.values[0], &in.values[29], dt_eskf);
    const auto t_p1 = diffusion::now();
    shadow_eskf_.step(quat.data(), gyro.data(), accel.data(), &in.values[0], &in.values[29], dt_eskf);
    const auto t_p2 = diffusion::now();

    const auto axis=[](float value) {
        const auto a=std::abs(value);
        return a<.18f?0.f:std::copysign(std::min(1.f,(a-.18f)/.82f),value);
    };
    if(!fallback_ && !passive_ && t>=next_input_ns_) {
        if(first_response_ && t-first_response_>400'000'000) {
            in.values[94]=.55f*std::max(0.f,axis(joy_ly));
            const float requested_yaw=.3f*axis(-joy_rx);
            const float dt=std::min(.04f,static_cast<float>(t-last_input_)*1e-9f);
            yaw_command_=limitYawRelease(yaw_command_,requested_yaw,dt);
            in.values[96]=yaw_command_;
        }
        last_cmd_[0]=in.values[94];
        last_cmd_[1]=in.values[95];
        last_cmd_[2]=in.values[96];

        diffusion::Odom odom{};
        std::memcpy(odom.magic,"G1DPOD01",8);
        odom.token=session_;
        odom.stamp=t;
        const auto dp=eskf_.dp_h();
        const auto vh=eskf_.vel_h();
        for(int j=0;j<3;++j) {
            odom.dp_h[j]=static_cast<float>(dp[j]);
            odom.vel_h[j]=static_cast<float>(vh[j]);
            odom.accel_b[j]=accel[j];
            odom.gyro_b[j]=gyro[j];
        }
        odom.dyaw=static_cast<float>(eskf_.dyaw());
        odom.contact_prob[0]=eskf_.contact_prob(0);
        odom.contact_prob[1]=eskf_.contact_prob(1);
        odom.nis[0]=eskf_.nis(0);
        odom.nis[1]=eskf_.nis(1);
        odom.slip_flag[0]=eskf_.slip_flag(0);
        odom.slip_flag[1]=eskf_.slip_flag(1);
        odom.zupt=eskf_.zupt();
        odom.valid=eskf_.valid();

        eskf_.commitPublishAccum();
        shadow_eskf_.commitPublishAccum();

        diffusion::OdomCum odom_cum{};
        std::memcpy(odom_cum.magic,"G1DPOC01",8);
        odom_cum.token=session_;
        odom_cum.stamp=t;
        odom_cum.seq=eskf_.pub_seq();
        const auto po=eskf_.pos_o();
        for(int j=0;j<3;++j) odom_cum.pos_o[j]=po[j];
        odom_cum.yaw_o=eskf_.yaw_o();
        odom_cum.valid=eskf_.valid();

        const bool ok_cum = diffusion::writeOdomCum(odom_cum);
        const bool ok_leg = diffusion::writeOdom(odom);
        if(!ok_cum || !ok_leg) {
            if(++odom_write_fail_ <= 5) {
                spdlog::warn("odom write failed (cum={} legacy={} count={})", ok_cum, ok_leg, odom_write_fail_);
            }
        }
        if(!diffusion::write(in)) returnToStand("policy input write failed");
        next_input_ns_=nextInputDeadline(t,next_input_ns_);
        last_input_=t;
    }

    if (!trace_buf_.empty()) {
        EskfTraceSample& s = trace_buf_[trace_head_];
        s.stamp_ns = t;
        s.last_depth_ns = response_depth_;
        s.step_idx = trace_step_++;
        s.pub_seq = static_cast<uint32_t>(eskf_.pub_seq());
        s.dt_s = static_cast<float>(dt_eskf);
        s.prim_us = static_cast<float>((t_p1 - t_p0) * 1e-3);
        s.shad_us = static_cast<float>((t_p2 - t_p1) * 1e-3);
        for(int j=0;j<4;++j) s.quat_wxyz[j] = quat[j];
        for(int j=0;j<3;++j) {
            s.gyro_b[j] = gyro[j];
            s.accel_b[j] = accel[j];
            s.cmd[j] = last_cmd_[j];
        }
        for(int j=0;j<12;++j) {
            s.q_legs[j] = in.values[j];
            s.dq_legs[j] = in.values[29+j];
        }
        const auto pv = eskf_.v_w(), pba = eskf_.b_a(), ppo = eskf_.pos_o();
        const auto sv = shadow_eskf_.v_w(), spo = shadow_eskf_.pos_o();
        for(int j=0;j<3;++j) {
            s.prim_v_w[j] = static_cast<float>(pv[j]);
            s.prim_ba[j] = static_cast<float>(pba[j]);
            s.prim_pos_o[j] = static_cast<float>(ppo[j]);
            s.shad_v_w[j] = static_cast<float>(sv[j]);
            s.shad_pos_o[j] = static_cast<float>(spo[j]);
        }
        s.prim_acc[0] = eskf_.foot_accepted(0);
        s.prim_acc[1] = eskf_.foot_accepted(1);
        s.shad_acc[0] = shadow_eskf_.foot_accepted(0);
        s.shad_acc[1] = shadow_eskf_.foot_accepted(1);
        s.shad_pt[0] = shadow_eskf_.foot_pt(0);
        s.shad_pt[1] = shadow_eskf_.foot_pt(1);
        s.prim_zupt = eskf_.zupt();
        s.shad_zupt = shadow_eskf_.zupt();

        trace_head_ = (trace_head_ + 1) % trace_buf_.size();
        if (trace_count_ < trace_buf_.size()) trace_count_++;
    }

    diffusion::Output out{};
    if(!fallback_ && !passive_ && diffusion::read(diffusion::output,out) &&
       std::memcmp(out.magic,"G1DPOUT1",8)==0 && out.token==session_ && out.stamp>response_ &&
       diffusion::fresh(out.stamp,65'000'000,t) && diffusion::fresh(out.depth,max_action_depth_age_ns,t)) {
        for(size_t i=0;i<29;++i) {
            if(!std::isfinite(out.q[i])) {
                spdlog::warn("Diffusion received a nonfinite target for joint {}", i);
                returnToStand("nonfinite policy target");
                break;
            }
        }
        if(!fallback_) {
            response_=out.stamp;
            response_depth_=out.depth;
            if(!first_response_) first_response_=t;
            std::copy(std::begin(out.q),std::end(out.q),target_.begin());
        }
    }
    if(response_ && !diffusion::fresh(response_,75'000'000,t))
        returnToStand("action watchdog expired");
    else if(response_ && !diffusion::fresh(response_depth_,max_action_depth_age_ns,t))
        returnToStand("depth used by the last action expired");
    else if(!response_ && t-session_>420'000'000)
        returnToStand("first action timed out");

    const float alpha=first_response_ ? std::min(1.f,(t-first_response_)*2.5e-9f) : 0.f;
    for(size_t i=0;i<29;++i) {
        auto& m=lowcmd->msg_.motor_cmd()[motor_slot_[i]];
        if(passive_) {
            m.kp()=0; m.kd()=3; m.dq()=0; m.tau()=0;
            continue;
        }
        const float kp=initial_kp_[i]+alpha*(kp_[i]-initial_kp_[i]);
        const float kd=initial_kd_[i]+alpha*(kd_[i]-initial_kd_[i]);
        if(!fallback_ && alpha>0.f) {
            const float center=in.values[i]+kd*in.values[29+i]/kp;
            const float desired=std::clamp(initial_[i]+alpha*(target_[i]-initial_[i]),lo_[i],hi_[i]);
            desired_[i]=desired;
            const float max_slew=(i<15)?0.015f:0.007f;
            const float rate=std::clamp(desired,sent_[i]-max_slew,sent_[i]+max_slew);
            sent_[i]=std::clamp(std::clamp(rate,center-effort_[i]/kp,center+effort_[i]/kp),lo_[i],hi_[i]);
        }
        m.q()=sent_[i]*signs_[i]; m.kp()=kp; m.kd()=kd; m.dq()=0; m.tau()=0;
    }
}
