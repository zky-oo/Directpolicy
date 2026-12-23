#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

class ImuLegESKF {
public:
    enum class Variant : uint8_t {
        kBaseline = 0,
        kB3GeomC10 = 1,
    };

    static constexpr double kGravity = 9.80665;
    static constexpr double kBiasClamp = 0.5;
    static constexpr double kSwingHeightGate = 0.020;
    static constexpr double kRisingSwingDz = 0.015;
    static constexpr double kRisingSwingVz = -0.05;
    static constexpr double kNisSoftGate = 9.0;
    static constexpr double kNisHardGate = 25.0;
    static constexpr double kZuptMaxDq = 0.08;
    static constexpr double kZuptMaxOmega = 0.05;
    static constexpr double kZuptMaxAccel = 0.30;

    static constexpr double kB3FootHalfLen = 0.085;
    static constexpr double kB3OmegaThresh = 0.4;
    static constexpr double kB3EdgePen = 0.5;
    static constexpr double kB3GeomZTol = 0.005;
    static constexpr double kB2DelayS = 0.020;
    static constexpr double kB2Sigma = 0.8;
    static constexpr double kB2TraceCap = 0.10;

    static Eigen::Matrix3d axisRot(int axis, double angle) {
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
        if (axis == 0) {
            R(1, 1) = c;  R(1, 2) = -s;
            R(2, 1) = s;  R(2, 2) = c;
        } else if (axis == 1) {
            R(0, 0) = c;  R(0, 2) = s;
            R(2, 0) = -s; R(2, 2) = c;
        } else {
            R(0, 0) = c;  R(0, 1) = -s;
            R(1, 0) = s;  R(1, 1) = c;
        }
        return R;
    }

    static Eigen::Matrix3d quatWxyzToRot(const double q_in[4], bool& ok) {
        Eigen::Vector4d q(q_in[0], q_in[1], q_in[2], q_in[3]);
        if (!q.allFinite()) {
            ok = false;
            return Eigen::Matrix3d::Identity();
        }
        const double n = q.norm();
        if (!(n > 1e-6)) {
            ok = false;
            return Eigen::Matrix3d::Identity();
        }
        q /= n;
        ok = true;
        // Eigen::Quaterniond(w, x, y, z)
        return Eigen::Quaterniond(q[0], q[1], q[2], q[3]).toRotationMatrix();
    }

    static void legFKAnkle(const double q6[6], const double dq6[6], bool is_right,
                           Eigen::Vector3d& ankle_pos_b, Eigen::Matrix3d& ankle_rot_b,
                           Eigen::Vector3d& ankle_vel_b, Eigen::Vector3d& ankle_omega_b) {
        const double sgn = is_right ? -1.0 : 1.0;
        // Exact G1 URDF leg chain (pelvis -> ankle_roll_link)
        const Eigen::Vector3d xyz[6] = {
            Eigen::Vector3d(0.0,       sgn * 0.064452,  -0.1027),
            Eigen::Vector3d(0.0,       sgn * 0.052,     -0.030465),
            Eigen::Vector3d(0.025001,  0.0,             -0.12412),
            Eigen::Vector3d(-0.078273, sgn * 0.0021489, -0.17734),
            Eigen::Vector3d(0.0,       sgn * -9.4445e-5,-0.30001),
            Eigen::Vector3d(0.0,       0.0,             -0.017558)
        };
        // origin rpy pitch: hip_roll = -0.1749, knee = +0.1749; others 0
        const double origin_pitch[6] = {0.0, -0.1749, 0.0, 0.1749, 0.0, 0.0};
        // joint axes: Y, X, Z, Y, Y, X
        const int axes[6] = {1, 0, 2, 1, 1, 0};

        Eigen::Vector3d pos = Eigen::Vector3d::Zero();
        Eigen::Matrix3d rot = Eigen::Matrix3d::Identity();
        Eigen::Vector3d vel = Eigen::Vector3d::Zero();
        Eigen::Vector3d omega = Eigen::Vector3d::Zero();

        for (int j = 0; j < 6; ++j) {
            const Eigen::Vector3d offset = rot * xyz[j];
            pos += offset;
            vel += omega.cross(offset);

            Eigen::Matrix3d pre_R = rot;
            if (origin_pitch[j] != 0.0) {
                pre_R = rot * axisRot(1, origin_pitch[j]);
            }
            rot = pre_R * axisRot(axes[j], q6[j]);
            omega += pre_R.col(axes[j]) * dq6[j];
        }

        ankle_pos_b = pos;
        ankle_rot_b = rot;
        ankle_vel_b = vel;
        ankle_omega_b = omega;
    }

    static void legFK(const double q6[6], const double dq6[6], bool is_right,
                      Eigen::Vector3d& sole_pos_b, Eigen::Vector3d& sole_vel_b) {
        Eigen::Vector3d pos, vel, omega;
        Eigen::Matrix3d rot;
        legFKAnkle(q6, dq6, is_right, pos, rot, vel, omega);
        const Eigen::Vector3d sole_offset(0.035, 0.0, -0.035);
        const Eigen::Vector3d sole_off_b = rot * sole_offset;
        sole_pos_b = pos + sole_off_b;
        sole_vel_b = vel + omega.cross(sole_off_b);
    }

    ImuLegESKF() {
        Eigen::Matrix<double, 6, 6> P0 = Eigen::Matrix<double, 6, 6>::Zero();
        P0.block<3, 3>(0, 0) = 1e-4 * Eigen::Matrix3d::Identity();
        P0.block<3, 3>(3, 3) = 1e-3 * Eigen::Matrix3d::Identity();
        P_ = P0;
    }

    void setVariant(Variant v) { variant_ = v; }

    void reset(const float quat_wxyz[4], const float a_imu_b[3],
               const float q_29[29], const float dq_29[29]) {
        double qd[4], ad[3], q29d[29], dq29d[29];
        for (int i = 0; i < 4; ++i) qd[i] = quat_wxyz[i];
        for (int i = 0; i < 3; ++i) ad[i] = a_imu_b[i];
        for (int i = 0; i < 29; ++i) { q29d[i] = q_29[i]; dq29d[i] = dq_29[i]; }
        reset(qd, ad, q29d, dq29d);
    }

    void reset(const double quat_wxyz[4], const double a_imu_b[3],
               const double q_29[29], const double dq_29[29]) {
        (void)q_29;
        (void)dq_29;
        bool ok = false;
        const Eigen::Matrix3d R_wb = quatWxyzToRot(quat_wxyz, ok);
        const Eigen::Vector3d a_imu(a_imu_b[0], a_imu_b[1], a_imu_b[2]);
        v_w_.setZero();
        if (ok && a_imu.allFinite()) {
            const Eigen::Vector3d g_vec(0.0, 0.0, kGravity);
            b_a_ = (a_imu - R_wb.transpose() * g_vec).cwiseMax(-kBiasClamp).cwiseMin(kBiasClamp);
            yaw_cur_ = std::atan2(R_wb(1, 0), R_wb(0, 0));
            valid_ = true;
        } else {
            b_a_.setZero();
            yaw_cur_ = 0.0;
            valid_ = false;
        }
        P_.setZero();
        P_.block<3, 3>(0, 0) = 1e-4 * Eigen::Matrix3d::Identity();
        P_.block<3, 3>(3, 3) = 1e-3 * Eigen::Matrix3d::Identity();

        dp_h_.setZero();
        yaw_prev_pub_ = yaw_cur_;
        dyaw_ = 0.0;
        vel_h_.setZero();
        pos_o_.setZero();
        yaw_o_ = 0.0;
        pub_seq_ = 0;
        both_rej_time_ = 0.0;
        conseq_rej_ticks_ = 0;
        nis_[0] = nis_[1] = 0.f;
        slip_flag_[0] = slip_flag_[1] = 0;
        contact_prob_[0] = contact_prob_[1] = 1.f;
        foot_accepted_[0] = foot_accepted_[1] = 0;
        foot_pt_[0] = foot_pt_[1] = 1;
        zupt_ = 0;
    }

    void step(const float quat_wxyz[4], const float omega_b[3], const float a_imu_b[3],
              const float q_29[29], const float dq_29[29], double dt = 0.001) {
        double qd[4], wd[3], ad[3], q12[12], dq12[12];
        for (int i = 0; i < 4; ++i) qd[i] = quat_wxyz[i];
        for (int i = 0; i < 3; ++i) { wd[i] = omega_b[i]; ad[i] = a_imu_b[i]; }
        for (int i = 0; i < 12; ++i) { q12[i] = q_29[i]; dq12[i] = dq_29[i]; }
        step(qd, wd, ad, q12, dq12, dt);
    }

    void step(const double quat_wxyz[4], const double omega_b[3], const double a_imu_b[3],
              const double q_legs[12], const double dq_legs[12], double dt = 0.001) {
        if (!std::isfinite(dt) || dt <= 0.0) {
            valid_ = false;
            return;
        }
        dt = std::clamp(dt, 1e-4, 0.02);

        bool q_ok = false;
        const Eigen::Matrix3d R_wb = quatWxyzToRot(quat_wxyz, q_ok);
        const Eigen::Vector3d omega(omega_b[0], omega_b[1], omega_b[2]);
        const Eigen::Vector3d a_imu(a_imu_b[0], a_imu_b[1], a_imu_b[2]);
        if (!q_ok || !omega.allFinite() || !a_imu.allFinite()) {
            valid_ = false;
            return;
        }
        for (int i = 0; i < 12; ++i) {
            if (!std::isfinite(q_legs[i]) || !std::isfinite(dq_legs[i])) {
                valid_ = false;
                return;
            }
        }
        valid_ = true;

        const double yaw = std::atan2(R_wb(1, 0), R_wb(0, 0));
        const Eigen::Matrix3d R_hz = axisRot(2, -yaw);
        const Eigen::Vector3d g_vec(0.0, 0.0, kGravity);

        // 1. Predict (1 kHz)
        const Eigen::Vector3d a_w = R_wb * (a_imu - b_a_) - g_vec;
        v_w_ += a_w * dt;

        Eigen::Matrix<double, 6, 6> F = Eigen::Matrix<double, 6, 6>::Identity();
        F.block<3, 3>(0, 3) = -R_wb * dt;
        Eigen::Matrix<double, 6, 6> Q = Eigen::Matrix<double, 6, 6>::Zero();
        Q.block<3, 3>(0, 0) = (0.15 * 0.15 * dt) * Eigen::Matrix3d::Identity();
        Q.block<3, 3>(3, 3) = (0.005 * 0.005 * dt) * Eigen::Matrix3d::Identity();
        P_ = F * P_ * F.transpose() + Q;
        P_ = 0.5 * (P_ + P_.transpose());

        // 2. Leg Kinematics Update with Mahalanobis Chi-Squared Slip Gating
        Eigen::Vector3d sole_pos_b[2], sole_vel_b[2], sole_h[2];
        const Eigen::Matrix3d R_leg = (0.10 * 0.10) * Eigen::Matrix3d::Identity();
        const Eigen::Matrix3d S0 = P_.block<3, 3>(0, 0) + R_leg;
        const auto S0_ldlt = S0.ldlt();
        Eigen::Vector3d v_meas[2], r_init[2];
        double nis_init[2];
        foot_pt_[0] = foot_pt_[1] = 1;
        foot_accepted_[0] = foot_accepted_[1] = 0;

        for (int i = 0; i < 2; ++i) {
            if (variant_ == Variant::kBaseline) {
                legFK(q_legs + 6 * i, dq_legs + 6 * i, i == 1, sole_pos_b[i], sole_vel_b[i]);
            } else {
                Eigen::Vector3d ap, av, aw_f;
                Eigen::Matrix3d ar;
                legFKAnkle(q_legs + 6 * i, dq_legs + 6 * i, i == 1, ap, ar, av, aw_f);
                const Eigen::Vector3d off_c = ar * Eigen::Vector3d(0.035, 0.0, -0.035);
                const Eigen::Vector3d pc = ap + off_c;
                const Eigen::Vector3d vc = av + aw_f.cross(off_c);
                sole_pos_b[i] = pc;
                sole_vel_b[i] = vc;

                const double foot_omega_y = std::abs((ar.transpose() * (omega + aw_f)).y());
                if (foot_omega_y > kB3OmegaThresh) {
                    const Eigen::Vector3d vmc = -R_wb * (vc + omega.cross(pc));
                    const Eigen::Vector3d rrc = vmc - v_w_;
                    const double nis_c = rrc.dot(S0_ldlt.solve(rrc));

                    const Eigen::Vector3d off_h = ar * Eigen::Vector3d(0.035 - kB3FootHalfLen, 0.0, -0.035);
                    const Eigen::Vector3d off_t = ar * Eigen::Vector3d(0.035 + kB3FootHalfLen, 0.0, -0.035);
                    const Eigen::Vector3d p_pts[2] = {ap + off_h, ap + off_t};
                    const Eigen::Vector3d v_pts[2] = {av + aw_f.cross(off_h), av + aw_f.cross(off_t)};
                    const double z_h = (R_wb * p_pts[0]).z();
                    const double z_t = (R_wb * p_pts[1]).z();
                    const bool allow[2] = {
                        z_h <= z_t + kB3GeomZTol,
                        z_t <= z_h + kB3GeomZTol,
                    };
                    double best_edge_nis = 1e18;
                    int best_idx = -1;
                    for (int c = 0; c < 2; ++c) {
                        if (!allow[c]) continue;
                        const Eigen::Vector3d vm = -R_wb * (v_pts[c] + omega.cross(p_pts[c]));
                        const Eigen::Vector3d rr = vm - v_w_;
                        const double nv = rr.dot(S0_ldlt.solve(rr));
                        if (nv < best_edge_nis) {
                            best_edge_nis = nv;
                            best_idx = c;
                        }
                    }
                    if (best_idx >= 0 && best_edge_nis <= kNisSoftGate &&
                        best_edge_nis + kB3EdgePen < nis_c) {
                        sole_pos_b[i] = p_pts[best_idx];
                        sole_vel_b[i] = v_pts[best_idx];
                        foot_pt_[i] = (best_idx == 0) ? 0 : 2;
                    }
                }
            }
            sole_h[i] = R_hz * (R_wb * sole_pos_b[i]);
            v_meas[i] = -R_wb * (sole_vel_b[i] + omega.cross(sole_pos_b[i]));
            r_init[i] = v_meas[i] - v_w_;
            nis_init[i] = r_init[i].dot(S0_ldlt.solve(r_init[i]));
        }
        const int low = (sole_h[0].z() <= sole_h[1].z()) ? 0 : 1;
        const int high = 1 - low;
        const double dz_feet = sole_h[high].z() - sole_h[low].z();
        const bool high_rising_swing = (dz_feet > kRisingSwingDz && v_meas[high].z() < kRisingSwingVz);

        int first = (nis_init[0] <= nis_init[1]) ? 0 : 1;
        if (high_rising_swing && nis_init[low] <= kNisHardGate) {
            first = low;
        }
        const int second = 1 - first;
        const int idx_order[2] = {first, second};
        bool first_accepted = false;
        bool any_accepted = false;
        for (int k = 0; k < 2; ++k) {
            const int i = idx_order[k];
            Eigen::Vector3d r = r_init[i];
            double nis_val = nis_init[i];
            if (k == 1) {
                r = v_meas[i] - v_w_;
                const Eigen::Matrix3d S = P_.block<3, 3>(0, 0) + R_leg;
                nis_val = r.dot(S.ldlt().solve(r));
            }
            nis_[i] = static_cast<float>(nis_val);

            // Exclude airborne rising swing foot and split-level secondary swing contamination.
            if (k == 1 && first_accepted &&
                ((i == high && high_rising_swing) ||
                 (dz_feet > kSwingHeightGate && nis_val > kNisSoftGate))) {
                slip_flag_[i] = 0;
                contact_prob_[i] = 0.f;
                continue;
            }

            Eigen::Matrix3d R_eff = R_leg;
            if (nis_val > kNisSoftGate) {
                slip_flag_[i] = 1;
                if (nis_val > kNisHardGate) {
                    contact_prob_[i] = 0.f;
                    continue;
                }
                const double ratio = nis_val / kNisSoftGate;
                R_eff = R_leg * (1.0 + ratio * ratio);
                contact_prob_[i] = static_cast<float>(0.25 * std::exp(-0.5 * (nis_val - kNisSoftGate) / 4.0));
            } else {
                slip_flag_[i] = 0;
                contact_prob_[i] = static_cast<float>(std::exp(-0.5 * nis_val / 4.5));
            }
            updateVel(r, R_eff);
            foot_accepted_[i] = 1;
            any_accepted = true;
            if (k == 0) first_accepted = true;
        }

        if (any_accepted) {
            both_rej_time_ = 0.0;
            conseq_rej_ticks_ = 0;
        } else {
            both_rej_time_ += dt;
            conseq_rej_ticks_++;
            if (variant_ == Variant::kB3GeomC10 && both_rej_time_ > kB2DelayS) {
                const double tr = P_(0, 0) + P_(1, 1) + P_(2, 2);
                if (tr < kB2TraceCap) {
                    P_.block<3, 3>(0, 0) += (kB2Sigma * kB2Sigma * dt) * Eigen::Matrix3d::Identity();
                }
            }
        }

        // 3. ZUPT + online bias refinement
        double max_dq = 0.0;
        for (int i = 0; i < 12; ++i) max_dq = std::max(max_dq, std::abs(dq_legs[i]));
        if (max_dq < kZuptMaxDq && omega.norm() < kZuptMaxOmega && a_w.norm() < kZuptMaxAccel) {
            zupt_ = 1;
            const Eigen::Matrix3d R_zupt = (0.002 * 0.002) * Eigen::Matrix3d::Identity();
            updateVel(-v_w_, R_zupt);

            const Eigen::Vector3d b_a_meas = a_imu - R_wb.transpose() * g_vec;
            const Eigen::Vector3d r_ba = b_a_meas - b_a_;
            const Eigen::Matrix3d R_ba = (0.05 * 0.05) * Eigen::Matrix3d::Identity();
            updateBias(r_ba, R_ba);
        } else {
            zupt_ = 0;
        }

        // 4. Accumulate heading-frame displacement & yaw over publish interval
        vel_h_ = R_hz * v_w_;
        dp_h_ += vel_h_ * dt;
        yaw_cur_ = yaw;
        dyaw_ = std::remainder(yaw_cur_ - yaw_prev_pub_, 2.0 * M_PI);
    }

    void resetPublishAccum() {
        dp_h_.setZero();
        yaw_prev_pub_ = yaw_cur_;
        dyaw_ = 0.0;
    }

    void commitPublishAccum() {
        yaw_o_ = std::remainder(yaw_o_ + dyaw_, 2.0 * M_PI);
        const double c = std::cos(yaw_o_);
        const double s = std::sin(yaw_o_);
        pos_o_.x() += c * dp_h_.x() - s * dp_h_.y();
        pos_o_.y() += s * dp_h_.x() + c * dp_h_.y();
        pos_o_.z() += dp_h_.z();
        pub_seq_++;
        resetPublishAccum();
    }

    Eigen::Vector3d dp_h() const { return dp_h_; }
    double dyaw() const { return dyaw_; }
    Eigen::Vector3d pos_o() const { return pos_o_; }
    double yaw_o() const { return yaw_o_; }
    uint64_t pub_seq() const { return pub_seq_; }
    Eigen::Vector3d vel_h() const { return vel_h_; }
    Eigen::Vector3d v_w() const { return v_w_; }
    Eigen::Vector3d b_a() const { return b_a_; }
    float nis(int i) const { return nis_[i]; }
    uint8_t slip_flag(int i) const { return slip_flag_[i]; }
    float contact_prob(int i) const { return contact_prob_[i]; }
    uint8_t foot_accepted(int i) const { return foot_accepted_[i]; }
    uint8_t foot_pt(int i) const { return foot_pt_[i]; }
    uint32_t conseq_rej_ticks() const { return conseq_rej_ticks_; }
    uint8_t zupt() const { return zupt_; }
    uint8_t valid() const { return valid_ ? 1 : 0; }

private:
    void updateVel(const Eigen::Vector3d& r, const Eigen::Matrix3d& R_eff) {
        const Eigen::Matrix3d S = P_.block<3, 3>(0, 0) + R_eff;
        const Eigen::Matrix<double, 6, 3> K =
            S.ldlt().solve(P_.block<3, 6>(0, 0)).transpose();
        const Eigen::Matrix<double, 6, 1> dx = K * r;
        v_w_ += dx.head<3>();
        b_a_ = (b_a_ + dx.tail<3>()).cwiseMax(-kBiasClamp).cwiseMin(kBiasClamp);
        Eigen::Matrix<double, 6, 6> IKH = Eigen::Matrix<double, 6, 6>::Identity();
        IKH.block<6, 3>(0, 0) -= K;
        P_ = IKH * P_ * IKH.transpose() + K * R_eff * K.transpose();
        P_ = 0.5 * (P_ + P_.transpose());
    }

    void updateBias(const Eigen::Vector3d& r_ba, const Eigen::Matrix3d& R_ba) {
        const Eigen::Matrix3d S = P_.block<3, 3>(3, 3) + R_ba;
        const Eigen::Matrix<double, 6, 3> K =
            S.ldlt().solve(P_.block<3, 6>(3, 0)).transpose();
        const Eigen::Matrix<double, 6, 1> dx = K * r_ba;
        v_w_ += dx.head<3>();
        b_a_ = (b_a_ + dx.tail<3>()).cwiseMax(-kBiasClamp).cwiseMin(kBiasClamp);
        Eigen::Matrix<double, 6, 6> IKH = Eigen::Matrix<double, 6, 6>::Identity();
        IKH.block<6, 3>(0, 3) -= K;
        P_ = IKH * P_ * IKH.transpose() + K * R_ba * K.transpose();
        P_ = 0.5 * (P_ + P_.transpose());
    }

    Variant variant_ = Variant::kBaseline;
    Eigen::Vector3d v_w_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d b_a_ = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 6, 6> P_ = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Vector3d dp_h_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d vel_h_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d pos_o_ = Eigen::Vector3d::Zero();
    double yaw_cur_ = 0.0;
    double yaw_prev_pub_ = 0.0;
    double dyaw_ = 0.0;
    double yaw_o_ = 0.0;
    uint64_t pub_seq_ = 0;
    double both_rej_time_ = 0.0;
    uint32_t conseq_rej_ticks_ = 0;
    float nis_[2] = {0.f, 0.f};
    float contact_prob_[2] = {0.f, 0.f};
    uint8_t slip_flag_[2] = {0, 0};
    uint8_t foot_accepted_[2] = {0, 0};
    uint8_t foot_pt_[2] = {1, 1};
    uint8_t zupt_ = 0;
    bool valid_ = false;
};
