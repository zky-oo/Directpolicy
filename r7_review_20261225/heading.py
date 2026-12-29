"""Heading control in the command frame. Yaw is positive left, angles in rad."""
import numpy as np


def course_command(request, yaw, reference=0., gain=.5, cap=.28, offset_y=0., lateral_gain=0.):
    """Only hold course on straight forward requests. Preserve turns and stops."""
    out = np.array(request, copy=True)
    e = np.asarray(reference) - np.asarray(yaw)
    correction = np.clip(gain * np.arctan2(np.sin(e), np.cos(e)) - lateral_gain * offset_y, -cap, cap)
    straight = (out[..., 0] > 0.) & (out[..., 1] == 0.) & (out[..., 2] == 0.)
    out[..., 2] = np.where(straight, correction, out[..., 2])
    return out


class ForwardProgress:
    """Apply heading correction per forward metre, averaged over 0.5 seconds.
    The estimate for the next control decision only uses completed sensor updates.
    """
    def __init__(self,n,window=25):
        self.dx=np.zeros((window,n))
        self.pos=None
        self.at=0

    def update(self,position,angle):
        p=np.asarray(position)[:,:2]
        if self.pos is not None:
            step=p-self.pos
            self.dx[self.at]=step[:,0]*np.cos(angle)+step[:,1]*np.sin(angle)
            self.at=(self.at+1)%len(self.dx)
        self.pos=p.copy()

    def scale(self,speed):
        out=np.zeros_like(np.asarray(speed),dtype=float)
        np.divide(self.dx.sum(0),len(self.dx)*.02*speed,out=out,where=speed>0)
        return out.clip(0.,1.)


class HeadingHold:
    """Single-robot relative heading, renewed when a manual turn or stop ends."""
    def __init__(self,lateral_gain=0.):
        self.reference=0.
        self.active=False
        self.reanchor=False
        self.origin=np.zeros(2)
        self.previous=np.zeros(2)
        self.offset_y=0.
        self.lateral_gain=lateral_gain

    def step(self,request,yaw,valid=True,position=None):
        vx,vy,w=request
        prev=self.previous
        if self.lateral_gain:
            self.previous=np.asarray(position[:2],dtype=float).copy()
        straight=vx>0. and vy==0. and w==0.
        if not straight or not valid:
            self.reanchor |= self.active or not valid or w!=0. or vy!=0. or vx<0
            self.active=False
            self.offset_y=0.
            return request.copy()
        if self.reanchor:
            self.reference=yaw
            self.origin=self.previous.copy()
            prev=self.previous
            self.reanchor=False
        self.active=True
        delta=prev-self.origin
        self.offset_y=delta[1]*np.cos(self.reference)-delta[0]*np.sin(self.reference)
        return course_command(request,yaw,self.reference,offset_y=self.offset_y,lateral_gain=self.lateral_gain)
