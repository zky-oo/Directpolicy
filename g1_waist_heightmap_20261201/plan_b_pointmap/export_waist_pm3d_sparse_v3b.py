"""Export the screened V3 checkpoint at both scales and verify every CFG path."""
from route1_guard import disk_guard
disk_guard()
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import isaacgym
import numpy as np
import onnx
import torch

from checkpoint_io import file_sha256
from fit_waist_v2_cmdcfg import NORM
from pointmap_cmdcfg_v3 import ARCH, TwoPassPointMapCmdCFGv3, load_pointmap_cmdcfg_v3_policy
from route1_guard import disk_guard
from export_waist_pm3d_sparse_dagger_r2 import CAMERA, INPUTS, META, ATOL

ROOT = Path(__file__).resolve().parent
from pointmap_cmdcfg import TwoPassPointMapCmdCFG, load_pointmap_cmdcfg_policy
from eval_waist_pm3d_sparse_v3b import checkpoint
PHASE = ROOT / 'waist_pm3d_sparse_v3b_phase1_eval.json'


def runtime(work):
    try:
        import onnxruntime as ort
    except ImportError:
        deps = work / 'ort_runtime'
        disk_guard()
        subprocess.run(['./run_3090.sh','python','-m','pip','install','--no-deps','--no-cache-dir',
                        '--disable-pip-version-check','--index-url','https://pypi.org/simple','--target',str(deps),
                        'onnxruntime==1.16.3','flatbuffers==24.3.25','coloredlogs==15.0.1','humanfriendly==10.0'],
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES']),check=True)
        sys.path.insert(0,str(deps))
        import onnxruntime as ort
    return ort


def verify(path, ort, fixtures, wrapper):
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    names = [i.name for i in graph.graph.initializer]
    for node in graph.graph.node:
        names.extend([node.name, *node.input, *node.output])
        assert node.op_type != 'Resize'
    assert all('height_scan' not in name.lower() for name in names)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])
    assert [(i.name,i.shape,i.type) for i in sess.get_inputs()] == [(k,v,'tensor(float)') for k,v in INPUTS.items()]
    assert sess.get_outputs()[0].shape == [1,4,29]
    stats = {}
    for label,feed in fixtures.items():
        pt = wrapper(*(torch.from_numpy(feed[k]) for k in INPUTS)).numpy()
        out = sess.run(['plan'],feed)[0]
        err = float(np.abs(out-pt).max())
        assert np.isfinite(err) and err <= ATOL, (path,label,err)
        stats[label] = err
    return stats


@torch.no_grad()
def main():
    disk_guard()
    phase = json.loads(PHASE.read_text())
    assert phase['complete']
    if not phase['export_required']:
        print('Export criteria unmet', phase['checks'], phase['improvement'])
        return
    winner = phase['winner']
    family = winner['family']
    OUT = ROOT / ('export_waist_pm3d_sparse_' + family)
    assert family in ('r2_hscan','v3b_hscan') and not OUT.exists()
    target, manifest, _, pin = checkpoint(winner['model'])
    assert pin == winner['checkpoint_sha256'] and file_sha256(CAMERA) == META['camera_sha256']
    loader, wrap = (load_pointmap_cmdcfg_policy,TwoPassPointMapCmdCFG) if family=='r2_hscan' else (load_pointmap_cmdcfg_v3_policy,TwoPassPointMapCmdCFGv3)
    model,diff,info = loader(target,NORM,'cpu',manifest)
    arch = model.model_config['command_cfg_arch']
    assert arch == ('pointmap_3d_spatial_cfg_v1' if family=='r2_hscan' else ARCH)
    if hasattr(model,'height_scan_decoder'):
        def decoder_called(*args):
            raise RuntimeError('Height scan decoder invoked during inference')
        model.height_scan_decoder.register_forward_pre_hook(decoder_called)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(2)
    rng = np.random.default_rng(20261203)
    fixtures = dict(zero={k:np.zeros(s,np.float32) for k,s in INPUTS.items()})
    for i in range(3):
        feed = {k:rng.standard_normal(shape).astype(np.float32) for k,shape in INPUTS.items()}
        feed['velocity_valid'] = (feed['velocity_valid']>0).astype(np.float32)
        feed['depth_age'] = np.abs(feed['depth_age'])
        fixtures['random_'+str(i)] = feed
        fixtures['det_z0_'+str(i)] = dict(feed, noise_action=np.zeros_like(feed['noise_action']),noise_state=np.zeros_like(feed['noise_state']))
    with TemporaryDirectory(prefix='.route1_export_',dir=ROOT) as temp:
        work = Path(temp)
        ort = runtime(work)
        staging = work/OUT.name
        staging.mkdir()
        parity, artifacts = {}, {}
        for scale in (1.2,1.25):
            for mode in ('cfg_step2',):
                disk_guard()
                key = mode+'_s'+str(scale)
                dest = (staging if mode=='cfg_step2' else work) / (key+'.onnx')
                wrapper = wrap(model,diff,mode,scale).eval()
                torch.onnx.export(wrapper,tuple(torch.from_numpy(v) for v in fixtures['zero'].values()),
                                  str(dest),opset_version=16,input_names=list(INPUTS),output_names=['plan'])
                parity[key] = verify(dest,ort,fixtures,wrapper)
                if mode=='cfg_step2':
                    artifacts[dest.name] = dict(bytes=dest.stat().st_size,sha256=file_sha256(dest))
                else:
                    dest.unlink()
        policy = dict(META, command_cfg_arch=arch, det_z0=True,default_variant=winner['variant'],
                      checkpoint_sha256=winner['checkpoint_sha256'])
        (staging/'policy_type.json').write_text(json.dumps(policy,indent=2)+'\n')
        result = dict(command_cfg_arch=arch,det_z0=True,export_go=phase['export_go'],checks=phase['checks'],improvement=phase['improvement'],
                      winner=winner,export_required=True,phase_sha256=file_sha256(PHASE),
                      training_manifest_sha256=info['manifest_sha256'],onnx=artifacts,
                      policy_type_sha256=file_sha256(staging/'policy_type.json'),
                      decoder_nodes=0,decoder_initializers=0,ort_version=ort.__version__,atol=ATOL,parity=parity)
        (staging/'manifest.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        staging.rename(OUT)
    print('EXPORTED',OUT,flush=True)


if __name__ == '__main__':
    main()
