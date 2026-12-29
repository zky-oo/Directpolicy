"""Task-level regressions. Run with python -B -m unittest test_r7."""
import unittest
import numpy as np
from acceptance import score,progression,grade,apply_acceptance
from heading import course_command,HeadingHold,ForwardProgress


def traces(n,speed=.5):
    q=np.zeros((n,13));q[:,6]=1.
    q[:,0]=np.arange(n)*speed*.02
    p=q.copy();p[:,0]+=speed*.02
    return q,p,np.zeros((n,2,3)),np.zeros((n,4)),np.tile([.5,0.,0.],(n,1))


class Tests(unittest.TestCase):
    def test_two_phases_share_reference(self):
        from approach import lateral_weight,CUT
        from field_report import command_audit
        n=CUT+10
        req=np.broadcast_to(np.array([.5,0.,0.]),(n,1,3))
        odom=np.zeros_like(req)
        odom[:,:,1]=.40
        y=np.r_[0.,odom[:-1,0,1]][:,None]
        yaw=np.full_like(y,.1)
        for label,pair in [('approach',[-.15,-.05]),('tail',[-.05,-.15]),(None,[-.15,-.15])]:
            gain=.25*lateral_weight(label,np.arange(n)[:,None])
            cmd=course_command(req,yaw,offset_y=y,lateral_gain=gain)
            np.testing.assert_allclose(cmd[CUT-1:CUT+1,0,2],pair)
            x=dict(live=np.ones(y.shape,bool),estimate=yaw,odom=odom,req=req,scheduled=req,
                   offset_y=y,cmd=cmd)
            a=command_audit(x,dict(loop=True,lateral_gain=.25,lateral_phase=label),CUT)
            self.assertEqual(a['cmd_mismatch_ticks'],0)

    def test_turned_frame_uses_last_position(self):
        controller=HeadingHold(.25)
        f=np.array([.5,0.,0.])
        controller.step(np.array([0.,0.,.3]),1.,True,[3.,5.])
        self.assertEqual(controller.step(f,np.pi/2,True,[4.,5.])[2],0.)
        self.assertEqual(controller.step(f,np.pi/2,True,[3.6,5.5])[2],0.)
        self.assertAlmostEqual(controller.step(f,np.pi/2,True,[3.2,6.])[2],-.1)
        self.assertEqual(controller.step(f,1.,False,[4.,6.5])[2],0.)
        self.assertEqual(controller.step(f,1.,True,[4.,6.5])[2],0.)

    def test_approach_drift_is_not_erased(self):
        from course_score import course,apply_course
        a,b,c,d,e=traces(200)
        a[:,1]=np.arange(200)*.003
        b[:,1]=a[:,1]+.003
        x={k:v[:,None] for k,v in dict(root=a,post=b,feet=c,force=d,scheduled=e,cmd=e,
            live=np.ones(200,bool),height=np.ones(200)).items()}
        result={'rows':[dict(passed=True,survived=True,level=6,excess_deg=0.,fail_class='passed')],'score_from':100}
        apply_acceptance(result,grade(x,result))
        v=course(x,result)
        apply_course(result,v)
        self.assertEqual((result['legacy_passed'],result['tail_passed'],result['passed']),(1,1,0))
        self.assertEqual(result['rows'][0]['fail_class'],'full_course_limit')
        self.assertEqual(v,course(x,result))
        self.assertIsNone(v['rows'][0]['first_goal'])
        x['root'][:,:,0]*=4.
        x['post'][:,:,0]*=4.
        self.assertTrue(course(x,result)['rows'][0]['goal'])
        self.assertFalse(course(x,result)['rows'][0]['passed'])
        x['height'][1,0]=.32
        self.assertFalse(course(x,result)['rows'][0]['goal'])

    def test_cross_track(self):
        req=np.array([[.5,0,0],[.5,0,0],[.5,0,0],[.5,0,.2],[.5,.1,0],[0.,0.,0.]])
        result=course_command(req,np.array([0.,.2,.52,.4,.2,.5]),
                  offset_y=np.array([.4,-.4,.8,.3,-.4,-.8]),lateral_gain=.25)
        np.testing.assert_allclose(result[:,2],[-.1,0.,-.28,.2,0,0],atol=1e-7)
        np.testing.assert_array_equal(result[:,:2],req[:,:2])

    def test_forward_weight(self):
        f=ForwardProgress(4)
        a=np.array([0.,np.pi/2,np.pi,-np.pi/2])
        u=np.stack([np.cos(a),np.sin(a)],axis=1)
        v=np.array([.5,.25,-.5,0.])
        for i in range(26):
            f.update(u*v[:,None]*.02*i,a)
        np.testing.assert_allclose(f.scale(np.full(4,.5)),[1.,.5,0.,0.])
        for _ in range(25):
            f.update(u*v[:,None]*.5,a)
        np.testing.assert_allclose(f.scale(np.full(4,.5)),0.,atol=1e-12)

    def test_limits(self):
        request=np.tile([.5,0.,0.],(4,1))
        got=course_command(request,[.20,-.30,1.,-2.])
        np.testing.assert_allclose(got[:,2],[-.1,.15,-.28,.28])
        np.testing.assert_array_equal(request[:,2],0.)
        z=course_command([.5,0.,0.],-np.pi+.05,np.pi-.05)
        self.assertAlmostEqual(z[2],-.05)

    def test_manual(self):
        course=HeadingHold()
        forward=np.array([.5,0.,0.])
        for request in (np.array([.5,.1,0.]),np.array([.5,0.,.2]),np.zeros(3),np.array([-.2,0.,0.]),
                        np.array([.5,0.,.0003]),np.array([.5,-.0001,0.])):
            np.testing.assert_array_equal(course.step(request,1.),request)
            np.testing.assert_array_equal(course.step(forward,1.),forward)
            self.assertAlmostEqual(course.step(forward,1.2)[2],-.1)
            np.testing.assert_array_equal(course.step(forward,-.4,False),forward)
            np.testing.assert_array_equal(course.step(forward,-.4),forward)

    def test_duration_and_direction(self):
        x=np.tile([.55,0,0],(76,1));dx=np.ones(76)*.001
        for gap in (.2,-.2):
            g=np.full(76,gap)
            self.assertEqual(progression(x,g,dx)['slow'],1)
            self.assertEqual(progression(x[:-1],g[:-1],dx[:-1])['slow'],0)
            self.assertEqual(progression(x,g,dx*5)['slow'],0)
            g[25]*=-1
            self.assertEqual(progression(x,g,dx)['slow'],0)
        self.assertEqual(progression(x,np.full(76,.16),dx)['slow'],0)
        x[10,2]=.25
        self.assertEqual(progression(x,np.full(76,.28),dx)['slow'],0)

    def test_peak(self):
        a,b,c,d,e=traces(120)
        self.assertTrue(score(a,b,c,d,e,True,True)['passed'])
        b[4,1]=.501
        self.assertFalse(score(a,b,c,d,e,True,True)['passed'])
        b[4,1]=.50
        b[3,5:7]=np.sin(np.radians(10.05)),np.cos(np.radians(10.05))
        self.assertFalse(score(a,b,c,d,e,True,True)['passed'])
        e[:,2]=.30
        self.assertIsNone(score(a,b,c,d,e,True,True)['straight'])
        self.assertFalse(score(a,b,c,d,e,False,True)['passed'])

    def test_old_latch_fails(self):
        # Full 14 seconds. The original latch can be reached before all later stalls.
        for start in range(30,380,5):
            a,b,c,d,e=traces(700)
            a[start:,0]-=np.minimum(np.arange(700-start),150)*.009
            b[:,0]=a[:,0]+.01
            b[start:start+150,0]-=.009
            c[start:start+151,1,0]=.22
            stats=score(a,b,c,d,e,True,True)
            self.assertTrue(stats["straight"])
            self.assertEqual(stats["slow"],1)
            self.assertFalse(stats["passed"])

    def test_stop_after_goal(self):
        a,b,c,d,e=traces(700)
        a[400:,0]=4.
        b[400:,0]=4.
        stat=score(a,b,c,d,e,True,True)
        self.assertTrue(stat['straight'])
        self.assertEqual(stat['slow'],0)
        self.assertEqual(stat['min_progress'],0.)
        self.assertFalse(stat['passed'])

    def test_applied_yaw_does_not_hide_failure(self):
        a,b,c,d,e=traces(120)
        b[9,1]=-.53
        cmd=e.copy();cmd[:,2]=.12
        x={k:v[:,None] for k,v in dict(root=a,post=b,feet=c,force=d,scheduled=e,cmd=cmd,
            live=np.ones(120,bool),height=np.ones(120)).items()}
        r={'rows':[dict(passed=True,survived=True,level=6,fail_class='passed')]}
        s=grade(x,r)
        apply_acceptance(r,s)
        self.assertEqual((r['legacy_passed'],r['passed'],r['pass_rate']),(1,0,0.))
        self.assertEqual(r['rows'][0]['fail_class'],'course_limit')
        self.assertEqual(s,grade(x,r))


if __name__=='__main__':unittest.main()
