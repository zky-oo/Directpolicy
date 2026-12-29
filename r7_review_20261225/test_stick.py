import unittest
import numpy as np
from stick_score import accepted,check_requests
from route_score import events
from route_control import RESTART,SCORE
from acceptance import progression


class TestStick(unittest.TestCase):
    def test_strict_rate(self):
        for n,t,want in ((9,10,False),(57,64,False),(58,64,True),(7,8,False),(8,8,True)):
            self.assertEqual(accepted(n,t),want)

    def test_request_and_sent(self):
        ref=np.zeros((RESTART,3),np.float32)
        ref[200:280,2]=.28
        schedule=np.zeros((RESTART+100,2,3),np.float32)
        schedule[:RESTART]=ref[:,None]
        schedule[RESTART:,:,0]=.55
        x={k:schedule.copy() for k in ('scheduled','cmd','req','student_cmd')}
        x['live']=np.ones(schedule.shape[:2],bool)
        x['live'][-3:,1]=False
        x['cmd'][-40:,:,2]=.06
        self.assertEqual(check_requests(x,RESTART,ref),197)
        x['student_cmd'][RESTART,0,0]=.5
        with self.assertRaises(AssertionError):check_requests(x,RESTART,ref)
        x['student_cmd'][RESTART,0,0]=.55
        x['scheduled'][205,1,2]=0
        with self.assertRaises(AssertionError):check_requests(x,RESTART,ref)

    def test_first_eight_matter(self):
        z=np.zeros((76,13))
        z[:,6]=1.
        feet=np.zeros((76,2,3))
        feet[:,1,0]=.20
        v=np.tile([.55,0.,0.],(76,1))
        r=events(z,z,feet,v,z[:,:3],z[:,0],start=RESTART)
        self.assertEqual(r['both'][0]['tick'],RESTART)
        def windows(k):
            return progression(v[k:],feet[k:,1,0],z[k:,0])['stall_windows']
        self.assertEqual(windows(SCORE-RESTART),0)
        self.assertEqual(windows(0),2)
