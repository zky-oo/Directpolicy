"""Offline tests with synthetic planes, native packets, and actual timestamp shapes."""
from pathlib import Path
import io
import hashlib
import tempfile
import unittest
import numpy as np
import depth_trace as trace
from depth_factor import residual, bridge, raw_horizontal


class GeometryTests(unittest.TestCase):
    def test_vertical_sign_and_rejection(self):
        grid=np.mgrid[-.5:.5:15j,-.5:.5:15j].reshape(2,-1).T
        points=np.c_[grid,np.zeros(len(grid))]
        for dz in (.02,-.025):
            y,why=residual(points,points,np.array([0,0,dz]))
            self.assertEqual(why,'ok')
            self.assertAlmostEqual(y,-dz)
        self.assertIsNone(residual(points,points,[3.,0.,0.])[0])
        self.assertIsNone(residual(points,points,[0.,0.,.15])[0])
        self.assertIsNone(residual(points[:10],points,[0.,0.,0.])[0])

    def test_pitch_down_rays(self):
        # Rotation maps camera forward to vertical down.
        R=np.array([[0,0,1],[0,1,0],[-1,0,0]])
        K=np.array([[30.,0.,10.],[0.,30.,10.],[0.,0.,1.]])
        p=raw_horizontal(np.ones((21,21)),np.ones((21,21)),K,(np.zeros(3),R,None),0.)
        self.assertEqual(p.shape,(361,3))
        self.assertTrue(np.allclose(p[:,2],-1.))

    def test_bridge_uses_only_available_time(self):
        def edge(k,l):
            self.assertTrue(4<=k<l<=36)
            return (l-k)*.0007,'ok'
        x,reason=bridge(4,36,np.arange(90),edge)
        self.assertEqual(reason,'full')
        self.assertAlmostEqual(x,.0224,delta=.0006)
        self.assertIsNone(bridge(4,36,np.arange(90),lambda a,b:(None,'unseen'))[0])
        self.assertIsNone(bridge(4,250,np.arange(260),edge)[0])


class TraceTests(unittest.TestCase):
    def packet(self,stamp):
        return trace.NATIVE.pack(b'G1DPDEP1',stamp,480,270,245.,245.,233.,135.)+bytes(480*270*2)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            native=root/'frame.bin'
            native.write_bytes(self.packet(10))
            cal=root/'cam.json'
            cal.write_bytes(b'{}')
            out=io.BytesIO()
            trace.stream(out, .012,native,cal)
            selected=np.array([[10,10,10,10],[10,10,10,40]])
            walk=root/'log.npz'
            np.savez(walk,source_ns=[20,45],vision_selected_ns=selected,session_ns=1)
            out.seek(0)
            result=trace.audit(out,walk,cal)
            self.assertEqual(result['all_slots_present'],1)
            self.assertEqual(result['present_by_slot'],[2,2,2,1])
            out.seek(0)
            cal.write_bytes(b'{"another": true}')
            with self.assertRaises(ValueError):
                trace.audit(out,walk,cal)

    def test_corrupted_or_unordered(self):
        packet=trace.encode(self.packet(120),130)
        footer=trace.BLOCK.pack(1,0,0)
        stamped=packet+footer
        self.assertEqual(list(trace.frames(io.BytesIO(stamped)))[0][2],self.packet(120))
        corrupt=bytearray(stamped)
        corrupt[35]^=1
        for broken in (stamped[:-1],stamped+b'0',corrupt,packet+packet+footer,
                       trace.BLOCK.pack(1,trace.MAX_BYTES+1,0),b''):
            with self.assertRaises(ValueError):
                list(trace.frames(io.BytesIO(broken)))


if __name__=='__main__':
    unittest.main(verbosity=2)
