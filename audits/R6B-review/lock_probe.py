"""Frozen open loop only. Sensor histories from old log. Constant synthetic depth. Cache encoder for repeated identical maps."""
from pathlib import Path
import os,hashlib
file=Path('../sim2real_dr_20261215/r5_sysid_20261219/scripts/offline_policy_probe.py')
code=file.read_text().split('    eval_idx = np.arange')[0]
exec(code+'''    return t,lock_m,norm_m,state114,cmd,mean_s,std_s,mean_c,std_c,mean_a,std_a,ref_upper,model,sampler,fk
''')
torch.set_num_threads(1)
if os.environ.get('CK'):
    CKPT=Path(os.environ['CK']);CKPT_SHA=hashlib.sha256(CKPT.read_bytes()).hexdigest()
t,lock,normal,state,cmd,ms,ss,mc,sc,ma,sa,ref,model,sampler,fk=main()
idx=np.arange(10,len(t),2)
idx=idx[lock[idx]]
print(CKPT_SHA,len(idx),t[idx[0]],t[idx[-1]])
hist=idx[:,None]+np.arange(-9,1)
x=state[hist]
assert np.min(cmd[hist,0])>.25 and np.max(abs(cmd[hist,1:]))<.05
target=state[normal,67:79].mean(0)
b=len(idx);ref_h=np.ones((b,10,15),np.float32);ref_h[:,:,:14]=ref
def ten(a):return torch.as_tensor(a,dtype=torch.float32)
with torch.inference_mode():
    enc=model.encode_pointmap
    for kind in ['pm_stairs_down','pm_flat']:
        v=enc(dict(pointmap=ten(build_grid_pm(kind)[None]),depth_age=ten([[1.,.7,.35,.03]])))
        model.encode_pointmap=lambda obs: v.expand(b,*v.shape[1:])
        for name,sl in [('ref',slice(0,0)),('invisible',slice(0,5)),('visible',slice(6,8)),('latest',slice(8,10)),('replace_mean',slice(6,10))]:
            st=x.copy()
            anchor=st[:,sl,67:79]
            anchor[:]=target if name=='replace_mean' else .825*anchor+.175*st[:,sl,:12]
            obs=dict(state=ten((st-ms)/ss),command=ten((cmd[hist]-mc)/sc),base_velocity_valid=torch.zeros((b,10),dtype=torch.bool),upper_reference=ten(ref_h))
            a,_=sampler.denoise(obs,torch.zeros(b,20,29),torch.zeros(b,20,204))
            pred=a[:,0].numpy()*sa+ma
            if name=='ref':base=pred
            dx=foot_dx_from_q(fk,pred)
            print(kind,name,'R_ahead',int((dx<0).sum()),'R_ahead_med_m',round(float(np.median(-dx)),5),'leg_delta_MAE_rad',round(float(abs(pred[:,:12]-base[:,:12]).mean()),6))
assert CKPT_SHA==hashlib.sha256(CKPT.read_bytes()).hexdigest()
