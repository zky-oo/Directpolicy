"""Close the same course loop for the live student and the teacher's next observation."""
import numpy as np
from heading import HeadingHold,course_command

BRANCH=415
RESTART=460
SCORE=468
RESCUE=SCORE+75
N_TICKS=793


def approach_pose(request):
    """Pin the nominal direction at BRANCH to the stair axis. Start on the upper landing."""
    u=request[:BRANCH].astype(float)
    assert np.all(u[:,1]==0.)
    increments=.02*u[:,2]
    initial=-increments.sum()
    heading=initial+np.cumsum(increments)-increments/2
    xy=-.02*(u[:,0]@np.stack([np.cos(heading),np.sin(heading)],axis=1))
    return xy,initial


class RouteControl:
    def __init__(self,n,lateral,release,restore_at=N_TICKS):
        self.holds=[HeadingHold(lateral) for _ in range(n)]
        self.lateral=lateral
        self.release=release
        self.restore_at=restore_at

    def enabled(self,k):
        return not (self.release and RESTART<=k<self.restore_at)

    def observation(self,k,request,angle):
        """The teacher sees k during the previous env.step. No mutation while previewing.
        Its only new input is yaw. Lateral correction uses k-1. On a new heading
        the position cancels because that same position becomes the new origin.
        """
        if not self.enabled(k):return request.copy()
        ref=np.array([a if h.reanchor else h.reference for h,a in zip(self.holds,angle)])
        p=np.stack([h.previous-h.origin for h in self.holds])
        offset=p[:,1]*np.cos(ref)-p[:,0]*np.sin(ref)
        offset[[h.reanchor for h in self.holds]]=0.
        return course_command(request,angle,ref,offset_y=offset,lateral_gain=self.lateral)

    def apply(self,k,request,angle,position):
        output=np.stack([h.step(cmd,a,True,p) for h,cmd,a,p in zip(self.holds,request,angle,position)])
        if not self.enabled(k):return request.copy()
        return output
