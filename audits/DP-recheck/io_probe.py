import runpy, tempfile,h5py,numpy as np
from pathlib import Path
u=runpy.run_path('tests_dp_review/test_dp_review_fixes.py')
from dr_recording_io import save_episode_compat
with tempfile.TemporaryDirectory(dir='/tmp') as td:
 for s in (4,10):
  for dag in (False,True):
   for mode in ('original','valid_fifo','wrong_fifo','wrong_sat','wrong_delay','wrong_tau','missing_delay'):
    arr,dep,meta=u['_make_episode_payload'](substeps=s,dagger=dag)
    p=Path(td)/(str(s)+str(dag)+mode+'.h5')
    executed=arr['executed_action'] if dag else arr['action']
    if mode!='original':
     tgt=np.repeat(np.vstack((executed[:1],executed[:-1]))[:,None,:],s,axis=1)
     if mode=='wrong_fifo': tgt[22,1,4]+=.35
     arr['physics_q_target_applied']=tgt
     tau=(tgt-arr['physics_q_pre'])*meta['pd_kp_effective']-arr['physics_dq_pre']*meta['pd_kd_effective']
     arr['physics_tau_applied']=np.clip(tau,-100,100)
     arr['physics_tau_saturated']=(abs(tau)>100).astype('uint8')
     if mode=='wrong_sat':arr['physics_tau_saturated'][:]=1
     if mode=='wrong_tau':arr['physics_tau_applied'][30,1,0]+=2
     if mode=='wrong_delay':meta['action_delay_ms']=40
     if mode=='missing_delay':del meta['action_delay_ms'];del meta['delay_substeps']
    try: save_episode_compat(p,arr,dep,meta,dagger=dag)
    except Exception as e:
     assert not p.exists() and not p.with_suffix('.h5.partial').exists()
     print(s,dag,mode,'REJECT',type(e).__name__,str(e)[:50])
    else:
     print(s,dag,mode,'PUBLISHED','max FIFO err after warmup',round(float(np.max(np.abs(arr['physics_q_target_applied'][2:]-executed[1:-1,None,:]))),3))
