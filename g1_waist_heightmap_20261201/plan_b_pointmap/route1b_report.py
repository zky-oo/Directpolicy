"""Verify the delivered run against its sources and render the simulation report."""
from route1_guard import disk_guard
disk_guard()
from pathlib import Path
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parent
def read(p):
    return json.loads((ROOT/p).read_text())
def sha(p):
    h=hashlib.sha256()
    with (ROOT/p).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()
def fmt(v,n):
    return "—" if v is None else ("{:."+str(n)+"f}").format(v)
def table(headers,rows):
    def line(cells):
        return "| "+" | ".join(map(str,cells))+" |"
    return "\n".join([line(headers),line(["---"]*len(headers))]+[line(row) for row in rows])
def cfg(v):
    return v.rsplit("_s",1)[-1]
def simrow(m,v,s):
    return [m,cfg(v),s["passes"],s["clean100"],s["swing_riser_scuff_count"],fmt(s["stance_tread_edge_violation_rate"],5)]
def main():
    disk_guard()
    screen_path="waist_pm3d_sparse_v3b_r36_screen.json"
    phase_path="waist_pm3d_sparse_v3b_phase1_eval.json"
    screen,phase=read(screen_path),read(phase_path)
    assert screen["complete"] and phase["complete"] and phase["screen_sha256"]==sha(screen_path)
    assert len(screen["candidates"])==8 and len(screen["baseline"])==2
    winner=phase["winner"]
    assert winner==screen["winner"]
    labels={"a1500":"A 1500","a2500":"A 2500","b3000":"B 3000","b5500":"B 5500","r2":"r2"}
    reports=[screen_path,phase_path]
    out=["# Improved Route 1 on InterHuman",
         "GPU 0 trained the 18-token r2_hscan policy and GPU 1 trained the 36-token v3b_hscan policy. All rollout outcomes below were measured in simulation.",
         "The highest-ranked trained configuration was **{} at CFG {}**. It met **{}/5** deterministic R-36 gates. Phase 1 returned **export_go = {}**.".format(labels[winner["model"]],cfg(winner["variant"]),sum(winner["gates"].values()),str(phase["export_go"]).lower())]
    r2="weights_sparse_dagger_r2/student_final.pt"
    assert sha(r2)=="300d9d71e501c4ecfbadc03b48df402c40823dda1b883fa2415ffa941a6a3156"
    val_rows=[]
    pins=[[r2,sha(r2)]]
    indexes=set()
    for family,steps in (("r2_hscan",(1500,2500)),("v3b_hscan",(3000,5500))):
        folder=Path("weights_sparse_"+family)
        init=read(folder/"initialization.json")
        if family=="r2_hscan":
            matched=init["matched_r2_val_diffusion"]
            gn=list(init["hscan_gradient_norms"].values())
            desc="A copied {} tensors from r2. Its original-split baseline reproduced the archived diffusion loss of {:.10f}. The height-only loss gave a finite, nonzero gradient on each of {} CNN parameters, with gradient norms {:.5f} to {:.5f}.".format(len(init["copied"]),matched,len(gn),min(gn),max(gn))
        else:
            desc="B copied {} tensors from r2. Its {} freshly initialized tensors belong to the token head, spatial position embedding and height-scan decoder.".format(len(init["copied"]),len(init["fresh_policy"]))
        out.append(desc)
        for step in steps:
            final=step==steps[-1]
            suffix="" if final else "_step"+str(step)
            mp=folder/("training_manifest"+suffix+".json")
            marker=folder/("completed"+suffix+".json")
            cp=folder/("student_final.pt" if final else "student"+suffix+".pt")
            m,done=read(mp),read(marker)
            assert done["checkpoint_sha256"]==sha(cp) and done["manifest_sha256"]==sha(mp)
            assert done["strict_reload"] and done["passed"] and m["gate4b"]["passed"]
            assert m["base_weights_sha256"]==pins[0][1] and m["initialization_sha256"]==sha(folder/"initialization.json")
            indexes.add(m["dataset"]["index_sha256"])
            if final:
                reports.append(str(marker))
            metrics=done["losses"]
            def vr(label,loss,gate):
                val_rows.append([family,label,fmt(loss["diffusion"],7),fmt(loss["action"],7),fmt(loss["L_foot_pos"],7),fmt(loss["hscan_mae"],6),fmt(loss["hscan_rmse"],6),gate])
            if step==steps[0]:
                vr("Initial",metrics["before"],"—")
                vr("Stage 1 end",metrics["stage1"],"—")
            vr(step,metrics["after"]["val"],"Pass")
            pins.extend([[str(cp),done["checkpoint_sha256"]],[str(mp),done["manifest_sha256"]]])
    assert len(indexes)==1
    data=m["dataset"]
    out+=["## Shared dataset",
          "{} base + {} teacher_1step27 + {} filtered r2 DAgger + {} accepted v3 DAgger episodes. The {} training episodes supplied {:,} windows and the {} validation episodes supplied {:,}. Seed overlaps and excluded-source counts were zero. The shared index SHA-256 was `{}`.".format(data["base"],data["by_source"]["teacher_1step27"],data["by_source"]["filtered_r2"],data["by_source"]["v3"],data["train"],data["train_windows"],data["val"],data["val_windows"],data["index_sha256"]),
          "## Validation",table(["Family","Stage 2 step or boundary","Diffusion","Action","L_foot_pos","Height MAE (m)","Height RMSE (m)","Gate 4B"],val_rows),
          "## R-36 deterministic screen",
          "Each delay used the same 36 episodes. Clean100 counts passing episodes with at least eight climb transitions and a one-step ratio of 1.0. Edge is the fraction of climbing stance ticks violating the tread-edge criterion. The 20 ms r2 controls reuse the pinned historical screen. The 30 ms r2 controls were run for this experiment."]
    for delay in ("20ms","30ms"):
        rows=[]
        for i,c in enumerate(screen["ranked"],1):
            rows.append([i]+simrow(labels[c["model"]],c["variant"],c["scores"][delay])+[sum(c["gates"].values())])
        out+=["### "+delay,table(["Rank incl. r2","Model and step","CFG","Pass /36","Clean100 /36","Scuffs","Edge","Gates /5"],rows)]
    out+=["## Phase 1","For each noise mode the winner ran the original 54 batches covering every Phase 1 variant. Suite A drift is the mean absolute change in height. F false lift is the far-approach false-lift rate."]
    families=[(labels[winner["model"]],phase["results"])]
    other=phase["other_family"]
    if other["det_z0"]:
        families.append((labels[other["screen"]["model"]],{"det_z0":other["det_z0"]}))
    for label,modes in families:
        rows=[]
        for mode,results in modes.items():
            for v in results["A"]:
                def suite(s):
                    return results[s].get(v,{})
                a,b,f,r=[suite(s) for s in ("A","B-20ms","F","R")]
                rows.append([mode,cfg(v),a["passes"],fmt(a["mean_z_drift_m"],5),fmt(a["mean_cost"],5),b.get("passes","—"),f.get("passes","—"),fmt(f.get("far_approach_false_lift_rate"),5),r.get("passes","—")])
        out+=[label,table(["Noise","CFG","A /18","A drift (m)","A mean cost","B-20 /12","F /12","F false lift","R /12"],rows)]
    rows=[]
    for mode,delays in phase["r36"].items():
        for delay,mets in delays.items():
            rows.append([mode,delay]+simrow(labels[winner["model"]],winner["variant"],mets)[2:])
    out+=["### Winner R-36",table(["Noise","Delay","Pass /36","Clean100 /36","Scuffs","Edge"],rows)]
    if not other["det_z0"]:
        out.append("The top alternate-family checkpoint was {} at CFG {}. Its complete deterministic scores appear in the R-36 table.".format(labels[other["screen"]["model"]],cfg(other["screen"]["variant"])))
    checks=phase["checks"]
    out+=["## Export decision","The full gate evaluated A, B-20ms and F in both noise modes and R-36 with deterministic noise. The alternate export rule used deterministic A 18/18 and improvement over r2 at the same CFG scale.",
          table(["Check group","Unmet gates"],[[k,", ".join(t for t,x in v.items() if not x) or "All passed"] for k,v in checks.items()]),
          "Improved R-36 measures versus matched r2 were {}.".format(", ".join(k for k,v in phase["improvement"].items() if v) or "none")]
    if phase["export_required"]:
        export=Path("export_waist_pm3d_sparse_"+winner["family"])
        ep=export/"manifest.json"
        em=read(ep)
        assert em["phase_sha256"]==sha(phase_path) and em["export_go"]==phase["export_go"]
        assert em["decoder_nodes"]==em["decoder_initializers"]==0 and em["atol"]<=2e-5
        graphrows=[]
        for f,desc in em["onnx"].items():
            assert sha(export/f)==desc["sha256"]
            err=max(em["parity"][Path(f).stem].values())
            assert err<=2e-5
            graphrows.append([f,fmt(err,9),desc["sha256"]])
        assert len(graphrows)==2
        out+=["Verified static FP32 ONNX exports in `{}`. Architecture `{}`, deterministic zero-noise input contract, zero decoder nodes and initializers, ONNX Runtime {}.".format(ROOT/export,em["command_cfg_arch"],em["ort_version"]),table(["ONNX","Max abs. error","SHA-256"],graphrows)]
        reports.append(str(ep))
    else:
        out.append("The winner did not qualify under either export rule. No ONNX was generated.")
    out+=["## Verified SHA-256",table(["Checkpoint or training manifest","SHA-256"],pins),table(["Delivered JSON","SHA-256"],[[p,sha(p)] for p in reports]),"Remote run directory `{}`.".format(ROOT)]
    target=ROOT/"waist_pm3d_sparse_v3b_summary.md"
    payload="\n\n".join(out)+"\n"
    if target.exists():
        assert target.read_text()==payload
    else:
        pending=target.with_suffix(".route1b_pending")
        pending.write_text(payload)
        pending.replace(target)
    print(sha(target),target.name)
if __name__=="__main__":
    main()
