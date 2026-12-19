"""Sensor-channel FK and contact-aided velocity; no simulator truth inputs."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


def quaternion_matrix(q):
    q=np.asarray(q,dtype=np.float64)
    q=q/np.linalg.norm(q,axis=-1,keepdims=True)
    x,y,z,w=np.moveaxis(q,-1,0)
    out=np.empty(q.shape[:-1]+(3,3))
    out[...,0,0]=1-2*(y*y+z*z);out[...,0,1]=2*(x*y-z*w);out[...,0,2]=2*(x*z+y*w)
    out[...,1,0]=2*(x*y+z*w);out[...,1,1]=1-2*(x*x+z*z);out[...,1,2]=2*(y*z-x*w)
    out[...,2,0]=2*(x*z-y*w);out[...,2,1]=2*(y*z+x*w);out[...,2,2]=1-2*(x*x+y*y)
    return out


def rotate(matrix,vector):
    return np.einsum('...ij,...j->...i',matrix,vector)


def rotation_6d(matrix):
    """First two columns, column-major concatenation (explicit Zhou convention)."""
    return np.asarray(matrix)[...,:,:2].swapaxes(-1,-2).reshape(matrix.shape[:-2]+(6,))


def axis_rotation(axis,angle):
    x,y,z=axis;skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    c=np.cos(angle)[...,None,None];s=np.sin(angle)[...,None,None]
    return c*np.eye(3)+(1-c)*np.outer(axis,axis)+s*skew


def rpy_matrix(rpy):
    r,p,y=rpy
    return axis_rotation(np.array([0.,0.,1.]),np.array(y)) @ axis_rotation(np.array([0.,1.,0.]),np.array(p)) @ axis_rotation(np.array([1.,0.,0.]),np.array(r))


class URDFFK:
    def __init__(self,path,joint_names):
        root=ET.parse(path).getroot();self.names=list(joint_names);self.joints=[]
        self.com_offsets={}
        for link in root.findall('link'):
            node=link.find('inertial/origin')
            self.com_offsets[link.get('name')]=np.fromstring(node.get('xyz','0 0 0'),sep=' ') if node is not None else np.zeros(3)
        children=set();parents=set()
        for j in root.findall('joint'):
            parent=j.find('parent').get('link');child=j.find('child').get('link')
            origin=j.find('origin');xyz=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            rpy=np.fromstring(origin.get('rpy','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
            axisnode=j.find('axis');axis=np.fromstring(axisnode.get('xyz'),sep=' ') if axisnode is not None else np.array([1.,0,0])
            axis=axis/np.linalg.norm(axis)
            name=j.get('name');kind=j.get('type')
            index=self.names.index(name) if kind in ['revolute','continuous'] else None
            self.joints.append((parent,child,xyz,rpy_matrix(rpy),axis,index))
            children.add(child);parents.add(parent)
        candidates=parents-children
        if len(candidates)!=1:raise ValueError('URDF must have one root')
        self.root=candidates.pop()
        self.sole_offsets={};self.heel_toe={}
        for side in ['left','right']:
            link=root.find("link[@name='%s_ankle_roll_link']"%side)
            points=[]
            for collision in link.findall('collision'):
                sphere=collision.find('geometry/sphere')
                if sphere is None:continue
                node=collision.find('origin');point=np.fromstring(node.get('xyz'),sep=' ')
                point[2]-=float(sphere.get('radius'));points.append(point)
            points=np.array(points)
            self.sole_offsets[side]=np.array([(points[:,0].min()+points[:,0].max())/2,0,points[:,2].min()])
            self.heel_toe[side]=np.array([[points[:,0].min(),0,points[:,2].min()],[points[:,0].max(),0,points[:,2].min()]])

    def compute(self,q,dq):
        q=np.asarray(q);dq=np.asarray(dq);n=len(q)
        pos={self.root:np.zeros((n,3))};rot={self.root:np.broadcast_to(np.eye(3),(n,3,3)).copy()}
        vel={self.root:np.zeros((n,3))};omega={self.root:np.zeros((n,3))}
        pending=list(self.joints)
        while pending:
            remaining=[]
            for parent,child,xyz,origin_R,axis,index in pending:
                if parent not in pos:remaining.append((parent,child,xyz,origin_R,axis,index));continue
                offset=rotate(rot[parent],np.broadcast_to(xyz,(n,3)))
                pos[child]=pos[parent]+offset
                vel[child]=vel[parent]+np.cross(omega[parent],offset)
                pre_R=rot[parent]@origin_R
                rot[child]=pre_R if index is None else pre_R@axis_rotation(axis,q[:,index])
                omega[child]=omega[parent].copy()
                if index is not None:omega[child]+=rotate(pre_R,np.broadcast_to(axis,(n,3)))*dq[:,index,None]
            if len(remaining)==len(pending):raise ValueError('Unresolved URDF tree')
            pending=remaining
        return pos,rot,vel,omega

    @staticmethod
    def point(kin,link,offset):
        pos,rot,vel,omega=kin
        off=rotate(rot[link],np.broadcast_to(offset,pos[link].shape))
        return pos[link]+off,vel[link]+np.cross(omega[link],off)


class ContactVelocityEstimator:
    def __init__(self,count,alpha=.35):
        self.value=np.zeros((count,3));self.alpha=alpha

    def update(self,kin,angular_b,contacts):
        pos,rot,vel,omega=kin
        valid=np.zeros(len(self.value),dtype=bool);spread=np.full(len(self.value),-1.)
        for eid,items in enumerate(contacts):
            candidates=[];weights=[]
            for link,point,force in items:
                if force<10:continue
                offset=rot[link][eid]@point
                p=pos[link][eid]+offset
                relative_v=vel[link][eid]+np.cross(omega[link][eid],offset)
                candidates.append(-relative_v-np.cross(angular_b[eid],p));weights.append(force)
            if candidates:
                candidates=np.array(candidates);weights=np.array(weights)
                estimate=np.average(candidates,axis=0,weights=weights)
                spread[eid]=np.sqrt(np.average(np.sum((candidates-estimate)**2,axis=1),weights=weights))
                if np.isfinite(estimate).all() and spread[eid]<.5:
                    self.value[eid]=(1-self.alpha)*self.value[eid]+self.alpha*estimate;valid[eid]=True
        return self.value.copy(),valid,spread
