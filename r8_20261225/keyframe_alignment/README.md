# R8 历史关键帧对齐与相对位移复核

这里的工具用于离线复核。生成的候选会保留很早的历史帧。它在实机原地踏步回放中放大了高度残差，当前只用于比较。没有修改训练脚本、控制器、策略引擎或常驻服务。

## 候选实现

- `build_candidate.py` 从固定版本的机载文件、训练选择器以及采集时实际执行的 `approach.trim_cache()` 生成单文件补丁。输入文件哈希不匹配时终止。保持采集时按行程查找、行程不足时按时间查找的行为，网络帧龄特征仍截在 1.5 秒。缓存最多 64 个已存关键帧，另有即时帧。
- 机载代码已有每拍运行的支撑脚里程计。只用它的水平增量计算查找行程，外部 ESKF 仍决定点云变换的 XYZ 和航向。保留捕获时刻插值、重复和倒序帧保护、锚点恢复、重置和最新深度检查。严格匹配时原先三个历史槽各自的硬帧龄上限会去掉。这可能放大漂移，详见本次对照。
- `test_history.py` 调用实际训练队列补丁，检查四个槽、边界、停顿、重启、重复帧、外部位姿保持和回退。脚本使用带相机配置的独立机载快照，不能在常驻 Python 进程中导入测试。
- `real_windows.py` 和 `contact_replay.py` 使用上次楼梯审计归档内的解析代码。没有逐帧实机图像，不能复原当时的视觉特征或断定实际落脚点。

## 本地复核

使用 Python 3、NumPy、SciPy。设 Q 为本目录，A 为 stair_audit_20261230，B 为 keyframes_20261230 的绝对路径。在一个空临时目录解开已保存的 evidence.tar.xz，无需再向 Orin 复制数据。示例中的 TEMP 是本次复算专用临时目录。source 必须是未经修改的机载快照。

```sh
cd "$TEMP"
tar -xJf "$A/evidence.tar.xz"
shasum -a 256 -c SHA256SUMS
python3 -B "$Q/build_candidate.py" "$TEMP/orin/pointmap_sparse.py" "$TEMP/generated"
cmp generated/pointmap_sparse.py "$B/pointmap_sparse.py"
(cd orin && git apply --check "$TEMP/generated/pointmap_sparse.patch")
python3 -B "$Q/test_history.py" orin/pointmap_sparse.py generated/pointmap_sparse.py
python3 -B "$Q/test_depth.py"
python3 -B "$Q/real_windows.py" generated/pointmap_sparse.py > real.replay.json
python3 -B "$Q/contact_replay.py" > contact.replay.json
python3 -B "$Q/verify.py" "$B"
```

`verify.py` 核对证据完整性和训练匹配，单独报告 1 厘米目标的状态。脚本退出成功不代表符合实机放行条件。

## 训练机 CPU 回放

在含有原始 R8 数据的训练机根目录运行。临时目录 S 内放以下小文件，任务完成后清理临时目录即可。不得把临时文件覆盖到训练目录。

- 复制本目录的脚本。将机载原件复制成 prior.py，将候选复制成 aligned.py。把机载 local_heightmap.py、pointmap_3d.py、g1.urdf、recording_math.py 和旧审计目录的 fixture.json 放在旁边。joint_names.json 只保存机载 contract.json 的 joint_names 数组。
- 运行目录含 r8_20261225 与 g1_waist_heightmap_20261201。各脚本单独运行，避免用于隔离选帧的投影替身污染模型核对进程。使用训练机原有 hsgym 环境。回放不需要 GPU。实际参与核对的数据包括 retrain/data、p1_dagger/data 和 p1_dagger/bc_native_supp 下仍保留的 train 目录，没有重建已清理的数据。

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=hsgym/bin/python3
"$PY" "$S/train_replay.py" --workers 4
"$PY" "$S/stance_replay.py"
FROM_Q=1 "$PY" "$S/stance_replay.py"
"$PY" "$S/truth.py"
"$PY" "$S/model_check.py"
"$PY" "$S/visual_replay.py"
"$PY" "$S/visual_replay.py" --multi
"$PY" "$S/visual_replay.py" --val
"$PY" "$S/visual_replay.py" --val --multi
"$PY" "$S/visual_replay.py" --val --multi --raw
"$PY" "$S/visual_replay.py" --multi --raw --terrain straight
"$PY" "$S/visual_replay.py" --multi --raw --terrain straight --offset 3
```

前五次输出分别对应 training_replay.jsonl、foot_replay.jsonl、joint_replay.jsonl、training_truth.json、model.jsonl。后七次共同构成 visual.jsonl。raw 指从仿真传感器保存的 96×54 原始采样提取几何，和策略过滤后有限点图分开。没有 480×270 实机动态验证。层级 6、8 各取前三条轨迹，offset 3 改用随后三条，每四个符合条件的时刻取一个。原始记录的校验和应由使用者从训练机归档核对，采样不能代替独立实机试次。

## 深度诊断边界

`device_probe.py` 只通过标准输入在独立进程检查代码，使用运行目录中的只读数据和暂存于内存的源码。验证时控制器已停止。它不创建控制报文。测试固定的输入图像和模拟位姿，再单独用真实关节日志检查行程来源。没有把图像与那趟历史动作假装成同步数据。

`depth_trace.py` 为未来经授权的短时诊断准备。本次仅用合成数据测试。它读取已有共享内存中的原生 uint16 深度及内参、时间戳，按帧无损压缩并输出到二进制管道。限时最多 20 秒，最多 600 帧或 96 MiB，任何限制到达即结束。不会启动相机、改变服务、向控制器发布数据或自动保存文件。传输慢时可能缺帧。离线检查用 `--check TRACE --walk WALK_NPZ --camera CAMERA_JSON`，校验相机配置、帧完整性和时间戳精确覆盖，禁止拿近邻图默默替换缺失帧。不能用于闭环控制。实机 1 厘米验收还需要与控制时钟对齐、精度已知且明显优于目标的独立位姿参照。
