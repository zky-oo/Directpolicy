"""Render 4 dual-view MP4 videos from recorded stepping_stones_columns traces via headless MuJoCo EGL."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path("/data/g1_stairs_work/ref_runtime")
ROBOT_XML = REPO / "thirdparty/holosoma/src/holosoma/holosoma/data/robots/g1/g1_29dof_rev_1_0.xml"


def render_one(npz_path: Path, out_mp4: Path) -> None:
    d = np.load(npz_path, allow_pickle=False)
    meta = json.loads(str(d["meta_json"]))
    root_arr = d["root"]
    q_arr = d["q"]
    kdq_arr = d["kdq"]
    h_arr = d["height"]
    alive_arr = d["alive"]
    time_arr = d["time"]
    origin = d["origin"]
    verts = d["vertices"]
    faces = d["faces"]
    names = [str(x) for x in d["joint_names"]]

    xml = ET.parse(ROBOT_XML).getroot()
    xml.find("compiler").set("meshdir", str(ROBOT_XML.parent / "meshes"))
    xml.find("compiler").set("fusestatic", "false")
    world = xml.find("worldbody")
    ET.SubElement(world, "light", pos="0 -3 6", dir="0 1 -1", directional="true", diffuse=".75 .75 .75")
    ET.SubElement(world, "light", pos="4 3 5", dir="-0.5 -0.5 -1", directional="true", diffuse=".4 .4 .4")
    visual = ET.SubElement(xml, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    ET.SubElement(visual, "headlight", diffuse=".6 .6 .6", ambient=".45 .45 .45", specular=".15 .15 .15")
    ET.SubElement(visual, "rgba", haze=".85 .88 .92 1")

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mj_stones_", dir="/data/g1_stairs_work/tmp") as scratch:
        meshfile = Path(scratch) / "local_terrain.obj"
        with meshfile.open("w") as f:
            np.savetxt(f, verts, fmt="v %.6f %.6f %.6f")
            np.savetxt(f, faces + 1, fmt="f %d %d %d")
        ET.SubElement(xml.find("asset"), "mesh", name="local_terrain", file=str(meshfile))
        ET.SubElement(
            world,
            "geom",
            name="local_terrain",
            type="mesh",
            mesh="local_terrain",
            group="2",
            contype="0",
            conaffinity="0",
            rgba=".45 .54 .62 1",
        )
        model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
        data = mujoco.MjData(model)
        addrs = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]

        renderer = mujoco.Renderer(model, height=420, width=640)
        cam = mujoco.MjvCamera()
        cam.distance = 3.2
        opt = mujoco.MjvOption()
        opt.geomgroup[0] = 0
        opt.geomgroup[1:3] = 1

        # 50 Hz -> 25 fps (step=2); repeat last frame 12x (~0.48s) so viewer sees final state cleanly
        idxs = list(range(0, len(time_arr), 2))
        if (len(time_arr) - 1) not in idxs:
            idxs.append(len(time_arr) - 1)
        idxs = idxs + [idxs[-1]] * 12

        cmd = [
            "/usr/bin/ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x512", "-r", "25", "-i", "-",
            "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(out_mp4),
        ]
        writer = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        font = ImageFont.load_default()
        mean_pix_sum = 0.0
        try:
            for idx in idxs:
                r = root_arr[idx]
                data.qpos[:3] = r[:3] - origin
                data.qpos[3:7] = r[[6, 3, 4, 5]]
                data.qpos[addrs] = q_arr[idx]
                mujoco.mj_forward(model, data)

                cam.lookat[:] = r[:3] - origin + np.array([0.15, 0.0, -0.15], dtype=np.float32)
                views = []
                for az, el, dist in ((90.0, -18.0, 3.3), (150.0, -24.0, 3.0)):
                    cam.azimuth = az
                    cam.elevation = el
                    cam.distance = dist
                    renderer.update_scene(data, camera=cam, scene_option=opt)
                    views.append(renderer.render().copy())

                canvas = np.zeros((512, 1280, 3), dtype=np.uint8)
                canvas[48:468] = np.concatenate(views, axis=1)
                mean_pix_sum += float(canvas[48:468].mean())

                pil = Image.fromarray(canvas)
                draw = ImageDraw.Draw(pil)
                status = "PASS" if meta["passed"] else "FAIL"
                color = (90, 235, 130) if meta["passed"] else (255, 110, 95)
                dx_cur = float(r[0] - root_arr[0, 0])
                top = (
                    "dp_rl_r6 (rl_iter300 D_c) | stepping_stones_columns | d%d (%dms) | env=%d L%d | %s (final dx=%.2fm, kdq=%.1f)"
                    % (meta["delay_substeps"], meta["delay_ms"], meta["env"], meta["level"], status, meta["dx_m"], meta["knee_max_dq"])
                )
                bot = (
                    "t=%.2fs | dx=%.2fm | base_h=%.3fm | knee_dq=%.1f rad/s | alive=%s | Left: Side View | Right: Rear-3/4 Follow View"
                    % (float(time_arr[idx]), dx_cur, float(h_arr[idx]), float(kdq_arr[idx]), bool(alive_arr[idx]))
                )
                draw.text((14, 16), top, fill=color, font=font)
                draw.text((14, 480), bot, fill=(235, 235, 235), font=font)
                writer.stdin.write(np.asarray(pil, dtype=np.uint8).tobytes())
        finally:
            writer.stdin.close()
            ret = writer.wait()
            renderer.close()
        avg_pix = mean_pix_sum / max(1, len(idxs))
        assert ret == 0, f"ffmpeg failed with code {ret}"
        assert avg_pix > 15.0, f"Rendered frame too dark: {avg_pix}"
        sz = out_mp4.stat().st_size
        assert sz > 50_000, f"MP4 too small: {sz}"
        print("RENDERED %s: size=%.1f KB, frames=%d, mean_pix=%.1f" % (out_mp4.name, sz / 1024.0, len(idxs), avg_pix), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, required=True)
    args = ap.parse_args()
    for name in ("stones_d4_success", "stones_d4_fail", "stones_d6_success", "stones_d6_fail"):
        render_one(args.in_dir / f"{name}.npz", args.in_dir / f"{name}.mp4")


if __name__ == "__main__":
    main()
