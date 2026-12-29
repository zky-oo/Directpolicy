"""Replay timing and attribution tests. No simulator, weights or robot required."""
import tempfile
import unittest
import numpy as np
from delivery import Delivery,observe
from r7_online import audit,verify
from short_compare import progress
from test_r7 import traces


class Intervention(unittest.TestCase):
    def test_actuator_constraints_are_not_labels(self):
        rec=Delivery(3,4)
        targets=np.arange(9,dtype=np.float32)[:,None,None]
        x=dict(live=np.ones((9,1),bool),target=targets,sent=targets.copy())
        for t in range(90):
            k=t//10
            desired=targets[max(0,(t-15)//10)]
            rate=desired-.02 if 45<=t<47 else desired
            sent=rate+.01 if t==58 else rate
            rec.step(k,desired,rate,sent)
            if t%10==9:x['sent'][k]=sent
        with tempfile.TemporaryDirectory() as d:
            rec.save(d)
            result=observe(d,x)['rows'][0]['first_four']
            self.assertEqual(result['substeps'],40)
            self.assertEqual(result['slew']['changed'],2)
            self.assertEqual(result['pd']['changed'],1)
            self.assertEqual(result['final']['changed'],3)
            x['target'][4]=0.
            with self.assertRaises(AssertionError):observe(d,x)

    def test_exclude_teacher_metres_and_short_failures(self):
        keys=('root','post','feet','force','scheduled')
        x={k:np.repeat(v[:,None],3,axis=1) for k,v in zip(keys,traces(150))}
        x.update(live=np.ones((150,3),bool),bad=np.zeros((150,3),bool))
        x['bad'][149,1]=True
        x['post'][:22,2,0]+=1.
        x['post'][22:,2,0]=x['root'][22:,2,0]
        stats=progress(x,22,150)
        self.assertEqual(stats['advanced'].tolist(),[True,False,False])
        self.assertIsNone(stats['ratio'][1])
        self.assertEqual(stats['ratio'][2],0.)

    def test_unmodified_schedule_is_an_independent_reference(self):
        raw=np.zeros((34,1,3),'f')
        raw[20:,:,0]=.5
        ks=np.arange(9,len(raw))
        target=raw.copy()
        target[:30]=0.
        hist=target[ks[:,None]-np.arange(9,-1,-1),0][:,None]
        z=dict(live=np.ones((len(raw),1),bool),startup_dt=.02,program=raw.copy(),
               scheduled=raw.copy(),req=target,cmd=target,estimate=np.zeros((len(raw),1)),
               odom=np.zeros_like(target),prediction_ticks=ks,input_cmd=hist)
        a=audit(z,.25)
        self.assertEqual(a['startup_blanked'],10)
        verify(a)
        z['input_cmd'][-1,0,9,0]=0.
        with self.assertRaises(AssertionError): verify(audit(z,.25))
        z['input_cmd'][-1,0,9,0]=.5
        z['req'][-1,0,0]=0.
        self.assertEqual(audit(z,.25)['schedule_mismatches'],1)


if __name__=='__main__':unittest.main()
