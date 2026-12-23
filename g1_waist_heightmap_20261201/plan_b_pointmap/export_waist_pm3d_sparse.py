"""Export Route 2 with recorded and synthetic CPU parity fixtures."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'export_waist_pm3d_sparse'
PIN = 'cf7cf36296e387d72d6260ede510c5cd7027c003abc3f76951b69312eb5b8832'
INPUTS = dict(state=[1,10,114], velocity_valid=[1,10], command=[1,10,3],
              reference=[1,10,15], pointmap=[1,4,4,54,96], depth_age=[1,4],
              noise_action=[1,20,29], noise_state=[1,20,204])
SIGNATURE = dict(inputs=[[key,1,value] for key,value in INPUTS.items()],
                 outputs=[['plan',1,[1,4,29]]])
CAMERA = Path('/var/tmp/g1_waist_d455_20261201/camera_waist_d455.json')
META = dict(policy_type='pointmap_3d_sparse', history_window=4, pointmap_shape=[4,4,54,96],
            keyframe_dist_m=[.54,.36,.18,0.], keyframe_time_s=[.90,.60,.30,0.],
            height_zero='lower_heading_frame_sole',
            camera_sha256='fb381e39c33ad2e49c3dfbd42a040d7ea69e463d73513be78e0abe7adfcf955e',
            normalizer_sha256='0d17c96c730212fbfb4ca7a0459d51adb810da87a46666eca94a5a8a3faf19d8',
            v6_io_signature=SIGNATURE)
ATOL = 2e-5


def verify(model, reference):
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(model, opts, providers=['CPUExecutionProvider'])
    assert session.get_providers() == ['CPUExecutionProvider']
    for actual, expected in ((session.get_inputs(), SIGNATURE['inputs']),
                             (session.get_outputs(), SIGNATURE['outputs'])):
        assert [(x.name,x.type,x.shape) for x in actual] == [
            (n,'tensor(float)',s) for n,_,s in expected]
    stats = {}
    with np.load(reference) as data:
        for label in data['fixture_names']:
            feed = {name:data[f'{label}/{name}'] for name in INPUTS}
            actual = session.run(['plan'], feed)[0]
            expected = data[f'{label}/plan']
            assert actual.shape == expected.shape and np.isfinite(actual).all()
            stats[str(label)] = float(np.max(np.abs(actual-expected)))
    print(json.dumps(stats,allow_nan=False))
    assert max(stats.values()) <= ATOL, stats


def fixtures():
    import fit_waist_pm3d_sparse as training
    import torch
    from pointmap_sparse import select_sparse_indices
    rng = np.random.default_rng(20261202)
    dataset = training.PointMapDataset('val', json.loads(training.NORM.read_text()))
    cases = {}
    provenance = {}
    with np.load(training.CACHE_META/'dx_to_riser.npz') as distances:
        for row, anchors, end in zip(dataset.episodes,dataset.dataset.anchors,dataset.ends):
            start = end-len(anchors)
            if row['source_group']=='flat_clean':
                groups = {'flat':np.arange(len(anchors))}
            elif row['source_group']=='far_stairs':
                dx = distances[row['episode_id']][anchors]
                groups = {'far_approach':np.flatnonzero((dx>=.65)&(dx<=2.2)),
                          'stair_climb':np.flatnonzero(dx<-.10)}
            else:
                continue
            for group, candidates in groups.items():
                label = f'{group}_1'
                if label in cases or not len(candidates):
                    continue
                i = int(candidates[len(candidates)//2])
                sample = dataset[start+i]
                batch = {key:{n:v[None] for n,v in sample[key].items()}
                         for key in ('obs','depth_raw')}
                with torch.no_grad():
                    training.build_pointmaps_on_gpu(batch)
                obs = batch['obs']
                mapping = dict(state='state',velocity_valid='base_velocity_valid',
                               command='command',reference='upper_reference',
                               pointmap='pointmap',depth_age='depth_age')
                cases[label] = {name:obs[key].numpy().astype(np.float32)
                                for name,key in mapping.items()}
                provenance[label] = dict(episode=row['episode_id'],anchor=int(anchors[i]),
                                         source='recorded_simulation',category=group)
            if len(cases)==3:
                break
    assert len(cases)==3, cases.keys()
    for label, source in [('blind_zone_sparse','stair_climb_1'),('all_invalid','flat_1')]:
        feed = cases[source].copy()
        pm = feed['pointmap'].copy()
        if label=='all_invalid':
            pm[:] = 0
        else:
            pm[..., :72] = 0
        feed['pointmap'] = pm
        cases[label] = feed
        provenance[label] = dict(source=source, category=label)
    for i, scale in enumerate((1.,3.),1):
        label = f'random_{i}'
        feed = {key:rng.standard_normal(shape,dtype=np.float32)*scale for key,shape in INPUTS.items()}
        feed['velocity_valid'] = rng.integers(0,2,size=INPUTS['velocity_valid']).astype('f')
        pm = feed['pointmap']
        pm[:,:,3] = rng.integers(0,2,size=pm[:,:,3].shape)
        pm[:,:,:3] *= pm[:,:,3:4]
        feed['depth_age'] = np.sort(rng.uniform(0,1.5,INPUTS['depth_age']).astype('f'))[:,::-1].copy()
        cases[label] = feed
        provenance[label] = dict(category='random', scale=scale)
    for feed in cases.values():
        for key in ('noise_action','noise_state'):
            feed[key] = rng.standard_normal(INPUTS[key],dtype=np.float32)
        for key,shape in INPUTS.items():
            assert list(feed[key].shape)==shape and feed[key].dtype==np.float32 and np.isfinite(feed[key]).all(), key
    return cases, provenance


def main():
    import fit_waist_pm3d_sparse as training
    import torch
    from checkpoint_io import file_sha256
    from pointmap_cmdcfg import load_pointmap_cmdcfg_policy, TwoPassPointMapCmdCFG

    if OUT.exists():
        raise FileExistsError(OUT)
    reserve = int(6.5*2**30)
    def disk(extra=0):
        free = shutil.disk_usage('/var/tmp').free
        assert free >= reserve+extra, free
        return free
    disk(300*2**20)
    weights = HERE/'weights_sparse/student_final.pt'
    assert file_sha256(weights)==PIN
    assert file_sha256(CAMERA)==META['camera_sha256']
    assert file_sha256(training.NORM)==META['normalizer_sha256']
    torch.set_num_threads(2)
    torch.backends.mha.set_fastpath_enabled(False)
    model,diff,info = load_pointmap_cmdcfg_policy(weights,training.NORM,'cpu',weights.with_name('training_manifest.json'))
    assert model.history_window==4
    cases, provenance = fixtures()
    def write(path,data):
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    with TemporaryDirectory(prefix='.pm3d-export-',dir=HERE) as tmp:
        out = Path(tmp)/OUT.name
        out.mkdir()
        for scale in (1.3,1.2):
            disk(125*2**20)
            tag = f'step2_s{scale}'
            key = f'cfg_{tag}'
            exporter = TwoPassPointMapCmdCFG(model,diff,'cfg_step2',scale).eval()
            golden = 'stair_climb_1'
            def args(feed):
                return tuple(torch.from_numpy(feed[k]) for k in INPUTS)
            onnx = out/f'{key}.onnx'
            ref = out/f'reference_inference_{tag}.npz'
            data = dict(fixture_names=np.array(list(cases)))
            with torch.no_grad():
                torch.onnx.export(exporter,args(cases[golden]),str(onnx),input_names=list(INPUTS),
                                  output_names=['plan'],opset_version=16,dynamo=False)
                for label,feed in cases.items():
                    plan = exporter(*args(feed)).numpy()
                    assert np.isfinite(plan).all()
                    for name,val in dict(feed,plan=plan).items():
                        data[f'{label}/{name}'] = val
                        if label==golden:
                            data[name] = val
            np.savez_compressed(ref,**data)
            result = subprocess.check_output([
                '/home/zky/miniconda3/envs/isaaclab/bin/python',__file__,'verify',str(onnx),str(ref)
            ], text=True)
            stats = json.loads(result)
            print(key,stats,flush=True)
            write(out/f'export_{tag}.json',dict(**META,variant=key,mode='cfg_step2',scale=scale,
                  checkpoint_sha256=PIN,weights_sha256=PIN,training_manifest_sha256=info['manifest_sha256'],
                  export_script_sha256=file_sha256(__file__),opset=16,dynamo=False,atol=ATOL,
                  ort_provider='CPUExecutionProvider',torch_version=str(torch.__version__),
                  max_abs_parity_error=max(stats.values()),parity_by_fixture=stats,
                  fixture_provenance=provenance,golden_fixture=golden,reference_file=ref.name,
                  reference_sha256=file_sha256(ref),onnx_sha256=file_sha256(onnx),bytes=onnx.stat().st_size,
                  engine_sha256=None,replan_hz=50,action_hz=50,camera_file=CAMERA.name,
                  camera_waist_d455=json.loads(CAMERA.read_text())))
        write(out/'policy_type.json',dict(**META,checkpoint_sha256=PIN,default_variant='cfg_step2_s1.3'))
        (out/'checksums.sha256').write_text(''.join(f'{file_sha256(p)}  {p.name}\n' for p in sorted(out.iterdir())))
        subprocess.run(['sha256sum','-c','checksums.sha256'],cwd=out,check=True)
        print('free bytes',disk(),flush=True)
        out.rename(OUT)


if __name__=='__main__':
    verify(*sys.argv[2:]) if sys.argv[1:2]==['verify'] else main()
