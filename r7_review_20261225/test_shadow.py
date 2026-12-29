"""Exercise the actual PointMap selectors and +1600 inference on CPU. No dynamics."""
from collections import defaultdict
import unittest
import numpy as np
from audit_samples import Collection,adapter,PLUS,predict
from pointmap_student_runtime import OnlineSparsePointMaps
from shadow import PairedCache


class Trial:
    def __init__(self):
        self.data=defaultdict(list)

    def record(self,**row):
        for k,v in row.items():self.data[k].append(np.array(v,copy=True))


class TestCache(unittest.TestCase):
    def test_identical_and_switched_inputs(self):
        c=Collection('poseT')
        sim=Trial()
        old=OnlineSparsePointMaps(1)
        s=adapter(PLUS)
        s.previous_command=c.x['cmd'][0,:1].copy()
        shadow=PairedCache(s,old,True)
        tracker=old.trackers[0]
        sensor=c.sensor
        inputs=c.observation(0,0)
        # Each of the repeated images is inserted with a new known capture pose.
        for j in range(320):
            t=j*.04
            pos=np.array([j*.021,0.,0.])
            tracker.pos_o=pos
            tracker.cum_dist=pos[0]
            tracker.add_depth(t,sensor['depth'][0,0].astype('f')*.001,sensor['depth_valid'][0,0],
                         sensor['depth_intrinsics'][0,0],(pos,0.,pos[0],c.initial[0],c.initial_q[0]))
            if j not in (5,319):continue
            steps=(250,) if j==5 else (1395,1400)
            outputs=[]
            for k in steps:
                old.maps[0],old.ages[0]=tracker.observe(k*.02)
                shadow.observe(sim,k,old)
                sim.record(cmd=s.previous_command)
                output=predict(s,[dict(inputs,pointmap=old.maps[0],depth_age=old.ages[0])])
                outputs.append(output)
            if j==5:
                np.testing.assert_array_equal(sim.data['delta4'][-1],0.)
                # Hold the identical pixels and perturb only a selected frame's age.
                shadow.alt_ages=[old.ages[0].copy()]
                shadow.alt_ages[0][0]=0.2
                predict(s,[dict(inputs,pointmap=old.maps[0],depth_age=old.ages[0])])
                self.assertFalse(sim.data['map_change'][-1][0])
                self.assertTrue(sim.data['age_change'][-1][0])
                self.assertTrue(sim.data['input_change'][-1][0])
            else:
                np.testing.assert_array_equal(sim.data['slots'][-2],sim.data['old_slots'][-2])
                np.testing.assert_array_equal(sim.data['slots'][-1],sim.data['new_slots'][-1])
                expected=(outputs[1]-outputs[0])*shadow.std
                np.testing.assert_allclose(expected,sim.data['delta4'][-1],atol=1e-6)
                self.assertTrue(np.array_equal(sim.data['delta4'][-1],sim.data['delta4'][-2]))
                self.assertGreater(shadow.new[0].keyframes[0][0],tracker.keyframes[0][0])


if __name__=='__main__':unittest.main()
