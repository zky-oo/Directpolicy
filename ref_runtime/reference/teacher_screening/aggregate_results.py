"""Aggregate completed, explicitly selected runs; keep superseded stones separate."""
from pathlib import Path
import argparse
import csv
import json
import math
import re

TERRAINS = ["stairs_up", "stairs_down", "slopes", "stepping_stones_columns"]
LABELS = {"stairs_up": "上楼梯", "stairs_down": "下楼梯", "slopes": "斜坡", "stepping_stones_columns": "梅花桩"}
PAIRS = ["low", "mid_low", "mid_high", "high"]


def csv_write(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = ap.parse_args()
    root = args.root
    raw = root / "raw"
    policy = json.loads((root / 'qualification_policy.json').read_text())
    angle_tolerance = math.radians(policy['max_joint_limit_excess_deg'])
    summaries = []
    episodes = []
    pushes = []
    for terrain in TERRAINS:
        stress_prefix = 'stress_v3_' if terrain == 'stepping_stones_columns' else 'stress_v2_'
        for case in ["nominal_v2_" + terrain] + [stress_prefix + terrain + "_" + pair for pair in PAIRS]:
            summary = json.loads((raw / case / "summary.json").read_text())
            assert summary["terrain"] == terrain
            assert summary["episodes"] == (20 if case.startswith("nominal") else 5)
            assert summary["runner_sha256"]
            if terrain == 'stepping_stones_columns':
                assert not summary['push_events'], 'User override forbids stones pushes'
            for event in summary["push_events"]:
                pushes.append(dict(case=case, terrain=terrain, profile="stress", **event))
            for row in summary["episode_rows"]:
                reasons = []
                if not row["survived"]: reasons.append("early_termination")
                if row["distance_m"] < 6: reasons.append("insufficient_progress")
                if row["min_base_height"] < .35: reasons.append("low_base_height")
                if row["vx_rmse"] > .35: reasons.append("tracking_rmse")
                if row["joint_limit_excess_rad"] > .001: reasons.append("joint_hard_limit")
                if row["nan_steps"]: reasons.append("non_finite")
                assert bool(row["success"]) == (not reasons)
                source_row = dict(row)
                source_row['legacy_strict_success'] = row['success']
                source_row['legacy_filter_reason'] = ';'.join(reasons)
                reasons = [reason for reason in reasons if reason not in ['tracking_rmse', 'joint_hard_limit']]
                if row['joint_limit_excess_rad'] > angle_tolerance:
                    reasons.append('joint_limit_excess_over_10deg')
                source_row['quality_pass'] = bool(row['nan_steps']==0 and row['joint_limit_excess_rad']<=angle_tolerance)
                source_row['success'] = not reasons
                source_row['qualification_max_joint_excess_deg'] = policy['max_joint_limit_excess_deg']
                episodes.append(dict(case=case, profile="nominal" if case.startswith("nominal") else "stress",
                                     episode_id=case + "_" + str(row["episode"]),
                                     filter_reason=";".join(reasons), **source_row))
            summaries.append(dict(case=case, data=summary))
    assert len(episodes) == 160
    table = []
    for terrain in TERRAINS:
        for profile in ["nominal", "stress"]:
            es = [e for e in episodes if e["terrain"] == terrain and e["profile"] == profile]
            ps = [p for p in pushes if p["terrain"] == terrain and profile == "stress"]
            applied = [p for p in ps if p["applied"]]
            on_terrain = [p for p in applied if p.get("on_terrain")]
            k = sum(e["behavior_success"] for e in es)
            valid = sum(e["success"] for e in es)
            total_steps = sum(e["steps"] for e in es)
            pooled = math.sqrt(sum(e["vx_rmse"] ** 2 * e["steps"] for e in es) / total_steps)
            row = dict(terrain=terrain, profile=profile, episodes=len(es),
                       push_condition='disabled_by_user' if terrain == 'stepping_stones_columns' else ('enabled' if profile == 'stress' else 'disabled'),
                       behavior_successes=k, behavior_success_rate=k / len(es),
                       filtered_successes=valid, filtered_success_rate=valid / len(es),
                       legacy_strict_successes=sum(e['legacy_strict_success'] for e in es),
                       qualification_max_joint_excess_deg=policy['max_joint_limit_excess_deg'],
                       vx_rmse=pooled, nan_steps=sum(e["nan_steps"] for e in es),
                       joint_limit_episodes=sum(e["joint_limit_excess_rad"] > angle_tolerance for e in es),
                       max_joint_limit_excess_rad=max(e["joint_limit_excess_rad"] for e in es),
                       max_joint_velocity_rad_s=max(e["max_joint_velocity"] for e in es),
                       friction_pairs=json.dumps(sorted(set((e["friction_static"],e["friction_dynamic"]) for e in es))),
                       push_events_applied=len(applied),push_events_recovered=sum(p["recovered"] is True for p in applied),
                       push_recovery_unresolved=sum(p["recovered"] is None for p in applied),
                       push_on_obstacle_events=len(on_terrain),push_on_obstacle_recovered=sum(p["recovered"] is True for p in on_terrain),
                       teacher_task_threshold_met=valid/len(es)>=.8,
                       full_data_release="NOT_STARTED")
            table.append(row)
    assert sum(r["episodes"] for r in table) == 160
    assert all(r["push_recovery_unresolved"] == 0 for r in table)
    csv_write(root / "teacher_screening.csv", table)
    csv_write(root / "episode_results.csv", episodes)
    csv_write(root / "push_events.csv", pushes)
    historical = []
    historical_pushes = []
    for pair in PAIRS:
        case = 'stress_v2_stepping_stones_columns_' + pair
        data = json.loads((raw / case / 'summary.json').read_text())
        historical.extend(dict(case=case, selected=False, exclusion='superseded_by_user_no_push_override', **e) for e in data['episode_rows'])
        historical_pushes.extend(dict(case=case, **e) for e in data['push_events'])
    csv_write(root / 'historical_stones_push_episodes.csv', historical)
    csv_write(root / 'historical_stones_push_events.csv', historical_pushes)
    selection = dict(current_screening_episodes=160, superseded_stones_push_episodes=20,
                     screening_episodes_executed=180, diagnostics_excluded=True,
                     user_override='stepping stones: no pushes; four friction cases replaced by v3')
    (root / "final_results.json").write_text(json.dumps(dict(qualification_policy=policy,selection=selection,summary=table,episodes=episodes,push_events=pushes),indent=2,ensure_ascii=False))
    lines = ["## 实测结果（当前选择）", "", "当前表包含 160 个筛查 episode：名义条件 80 个、压力条件 80 个。按用户最新要求，梅花桩压力条件仅改变摩擦，不施加推扰；其余三种地形保留摩擦与推扰。另保留已被替换的梅花桩带推扰 20 个历史回合，因此累计完成 180 个有效筛查回合；专项诊断、短测和作废边界 v1 不计入此表。", "",
             "**当前按用户新标准：成功完成任务且实际关节角超出模型限位≤10°即合格。速度RMSE保留为指标，不另作否决；旧0.001rad筛选只保留为历史字段。原始仿真记录未修改，无需重跑即可重新判定。**", "",
             "| 地形 | 名义行走 | 新标准合格 | vx RMSE (m/s) | 压力条件行走 | 新标准合格 | 推扰恢复/实际次数 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for terrain in TERRAINS:
        nominal = next(r for r in table if r["terrain"] == terrain and r["profile"] == "nominal")
        stress = next(r for r in table if r["terrain"] == terrain and r["profile"] == "stress")
        recovery = '取消推扰' if terrain == 'stepping_stones_columns' else f"{stress['push_events_recovered']}/{stress['push_events_applied']}"
        lines.append(f"| {LABELS[terrain]} | {nominal['behavior_successes']}/20 | {nominal['filtered_successes']}/20 | {nominal['vx_rmse']:.3f} | {stress['behavior_successes']}/20 | {stress['filtered_successes']}/20 | {recovery} |")
    lines += ['', '梅花桩无推扰摩擦对照：四组各 4/5，合计 16/20；同布局的旧带推扰结果为 11/20，仅作历史对照，未与新回合重复计入当前成功率。名义条件的难度分层与五布局压力条件不同，不能把 16/20 和名义 14/20 直接视为同一分布的改善。']
    lines += ["", "推扰恢复是实际事件层面的条件统计，含走出障碍后的平地事件；障碍段事件单独写入 CSV。四组摩擦使用成对的五个布局，恢复次数不代表同等数量的独立地形试验。恢复率目标值尚未在 FINAL 中给出数值，本报告不擅自设定通过阈值。", "",
              "本轮仍处于教师测试阶段，尚未启动正式采集。下楼按当前标准已合格；完整训练数据接口、contact4、速度估计器与深度链是后续采集实现工作，不再以旧微小越限门槛否决教师。", "",
              "### 深度与数值复核", "", "| 地形 | 20 s 深度帧数 | 点到网格样本数 | 网格残差 p95 (m) | NaN 步数 | 硬限位最大超出 (rad) |", "|---|---:|---:|---:|---:|---:|"]
    for terrain in TERRAINS:
        s=next(x["data"] for x in summaries if x["case"] == "nominal_v2_" + terrain)
        mesh=s["depth_mesh_residual"]
        assert s["camera_frames"] == 600 and mesh and mesh["samples"] > 0
        lines.append(f"| {LABELS[terrain]} | {s['camera_frames']} | {mesh['samples']} | {mesh['p95_m']:.3g} | {s['nan_steps']} | {s['max_joint_limit_excess_rad']:.6f} |")
    lines += ["", "上述是同一仿真网格上的干净相机坐标/射线一致性检查；微小残差不是实机标定精度，也不能替代无穿透验收。实际使用的 actor 参数和动作均检查为有限值，诊断轨迹降采样保存为 10 Hz，验收统计为全部 50 Hz 控制步。20 个名义 episode 是小样本、固定分层难度筛查，不能直接解释为总体可靠性保证。", ""]
    block = "\n".join(lines)
    report = root / "测试报告.md"
    text=report.read_text()
    text=text.replace("- 验证状态：v2 复测进行中，最终结果表随后写入。", "- 验证状态：COMPLETED（原生教师仿真实测与所列统计）；完整数据规范尚未放行。")
    if "<!-- RESULTS_BEGIN -->" in text:
        text=re.sub(r"<!-- RESULTS_BEGIN -->.*?<!-- RESULTS_END -->", "<!-- RESULTS_BEGIN -->\n"+block+"\n<!-- RESULTS_END -->",text,flags=re.S)
    else:
        text=text.replace("## Material Passport", "<!-- RESULTS_BEGIN -->\n"+block+"\n<!-- RESULTS_END -->\n\n## Material Passport",1)
    report.write_text(text)
    print(json.dumps(table,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
