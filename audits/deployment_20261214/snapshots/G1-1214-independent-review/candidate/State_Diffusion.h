#pragma once
#include "FSM/FSMState.h"
#include "DiffusionIPC.h"
#include "ImuLegESKF.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#pragma pack(push, 1)
struct EskfTraceSample {
    uint64_t stamp_ns, last_depth_ns;
    uint32_t step_idx, pub_seq;
    float dt_s, prim_us, shad_us;
    float quat_wxyz[4], gyro_b[3], accel_b[3], q_legs[12], dq_legs[12], cmd[3];
    float prim_v_w[3], prim_ba[3], prim_pos_o[3], shad_v_w[3], shad_pos_o[3];
    uint8_t prim_acc[2], shad_acc[2], shad_pt[2], prim_zupt, shad_zupt;
};
#pragma pack(pop)
static_assert(sizeof(EskfTraceSample) == 252);

class State_Diffusion final : public FSMState {
public:
    State_Diffusion(int id, std::string name);
    ~State_Diffusion();
    void enter() override;
    void run() override;
    void exit() override;
private:
    void returnToStand(const char* reason);
    void traceWorker();
    static void writeTraceBuffer(const std::vector<EskfTraceSample>& buf,
                                 size_t count, size_t head, uint64_t session,
                                 uint32_t odom_fail, const char* reason);
    std::array<int,29> motor_slot_{};
    std::array<float,29> target_{}, desired_{}, sent_{}, initial_{}, signs_{}, kp_{}, kd_{}, effort_{}, lo_{}, hi_{};
    std::array<float,29> initial_kp_{}, initial_kd_{};
    std::array<float,3> last_cmd_{};
    uint64_t session_=0, last_input_=0, response_=0, response_depth_=0, first_response_=0, last_eskf_ns_=0;
    uint64_t next_input_ns_=0;
    float yaw_command_=0.f;
    bool fallback_=false, passive_=false, active_=false;
    ImuLegESKF eskf_;
    ImuLegESKF shadow_eskf_;
    std::vector<EskfTraceSample> trace_buf_, flush_buf_;
    size_t trace_head_=0, trace_count_=0;
    uint32_t trace_step_=0, odom_write_fail_=0;
    std::mutex trace_mu_;
    std::condition_variable trace_cv_;
    std::thread trace_thread_;
    bool trace_pending_=false, trace_stop_=false;
    size_t flush_head_=0, flush_count_=0;
    uint64_t flush_session_=0;
    uint32_t flush_odom_fail_=0;
};
REGISTER_FSM(State_Diffusion)
