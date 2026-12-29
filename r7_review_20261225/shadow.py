"""Use both keyframe selectors on every camera capture, with identical pose and depth.

The simulator consumes only one of the two plans. The other gets the same ten
observations, commands, references, noise tensors and *incoming* fusion state.
"""
import numpy as np
from approach import CUT,trimmed_add_depth


class PairedCache:
    def __init__(self,student,online,switch):
        from pointmap_sparse import SparsePointMapTracker
        self.switch=switch
        self.new=[SparsePointMapTracker() for t in online.trackers]
        trim=trimmed_add_depth()
        for original,other in zip(online.trackers,self.new):
            add=original.add_depth
            def push(*args,add=add,other=other):
                add(*args)
                trim(other,*args)
            original.add_depth=push
        self.student=student
        self.std=np.asarray(student.stats['action']['std'],'f')
        self.denoise=student.sampler.denoise
        student.sampler.denoise=self.predict

    def observe(self,trial,step,online):
        self.trial=trial
        self.step=step
        self.use_trim=self.switch and step>=CUT
        orig=online.trackers
        group=self.new if self.use_trim else orig
        def times(g):
            return np.stack([t.selected[0] if t.selected else np.full(4,-1.) for t in g])
        old_times=times(orig);new_times=times(self.new)
        for a,b in zip(orig,self.new):
            b.pos_o,b.yaw_o,b.floor=a.pos_o,a.yaw_o,a.floor
        self.probe=step>=250 and step%5==0
        if self.probe or self.use_trim:
            maps,ages=map(list,zip(*(t.observe(step*.02) for t in self.new)))
            if self.use_trim:
                self.alt_maps,self.alt_ages=online.maps,online.ages
                online.maps,online.ages=maps,ages
            else:
                self.alt_maps,self.alt_ages=maps,ages
        trial.record(cache_n=[len(t.keyframes) for t in group],
                     oldest=[t.keyframes[0][0] if t.keyframes else -1. for t in group],
                     slots=new_times if self.use_trim else old_times,age=online.ages,
                     old_slots=old_times,new_slots=new_times,distance=[t.cum_dist for t in orig])

    def predict(self,obs,za,zs):
        import torch
        actual=self.denoise(obs,za,zs)
        if not self.probe:return actual
        alt=obs.copy()
        for k,v in (('pointmap',self.alt_maps),('depth_age',self.alt_ages)):
            alt[k]=torch.as_tensor(np.stack(v),device=obs[k].device)
        plan=self.denoise(alt,za,zs)
        a=actual[0][:,:4].detach().cpu().numpy()
        b=plan[0][:,:4].detach().cpu().numpy()
        if self.use_trim:a,b=b,a
        # Difference in immediate raw outputs in radians before actuator limiting.
        # Both hypothetical paths start with the same previous plan.
        from pointmap_student_runtime import W_MOVE,W_STOP
        current=self.trial.data['cmd'][-1]
        older=self.student.previous_command
        continuity=np.clip(1.-np.abs(current-older).max(1)/.1,0.,1.)
        moving=np.abs(current).max(1)>=.01
        w=np.where(moving,1.-W_MOVE,1.-W_STOP)*continuity
        diff=(b-a)*self.std
        current_delta=diff[:,0]*(1.-w[:,None])
        maps=(alt['pointmap']!=obs['pointmap']).flatten(1).any(1)
        age=(alt['depth_age']!=obs['depth_age']).any(1)
        self.trial.record(probe_step=self.step,delta4=diff,delta_now=current_delta.astype('f'),
                          map_change=maps.cpu().numpy(),age_change=age.cpu().numpy(),
                          input_change=(maps|age).cpu().numpy())
        return actual
