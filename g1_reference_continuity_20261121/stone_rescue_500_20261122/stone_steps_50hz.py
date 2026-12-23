"""Locate unsupported swing/landing events on the original mesh's top surfaces."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt, label


class Surface:
    def __init__(self, terrain_file):
        import warp as wp
        from audit_approach import ground_depth
        from holosoma.utils.warp_utils import convert_to_wp_mesh

        with np.load(terrain_file) as data:
            self.tile = data['tile']
            vertices, faces = data['vertices'], data['faces']
        self.origin = (self.tile[:2] - [1.6,2.2]).astype(float)
        self.cell = .008
        x, y = np.meshgrid(np.arange(690),np.arange(550),indexing='ij')
        xy = self.origin+self.cell*np.stack((x,y),axis=-1)
        points = np.column_stack((xy.reshape(-1,2), np.full(x.size, .35))).astype(np.float32)
        dirs = np.zeros_like(points)
        dirs[:,2] = -1
        mesh = convert_to_wp_mesh(vertices,faces,'cpu')
        output = wp.empty(len(points),dtype=float,device='cpu')
        wp.launch(ground_depth,dim=len(points),inputs=[
            mesh.id, wp.array(points,dtype=wp.vec3,device='cpu'),
            wp.array(dirs,dtype=wp.vec3,device='cpu'),output], device='cpu')
        self.height = (.35-output.numpy()).reshape(x.shape)
        ground = self.height > -.12
        self.labels, _ = label(ground)
        self.margin = (distance_transform_edt(ground)-distance_transform_edt(~ground))*self.cell
        _, self.platform, _ = self.query(self.tile[None,:2])
        self.platform = int(self.platform[0])

    def query(self, xy):
        idx = np.rint((np.nan_to_num(xy, nan=-1e6)-self.origin)/self.cell).astype(int)
        i,j = idx[...,0],idx[...,1]
        valid = (i>=0)&(j>=0)&(i<self.height.shape[0])&(j<self.height.shape[1])
        i = np.clip(i,0,self.height.shape[0]-1)
        j = np.clip(j,0,self.height.shape[1]-1)
        return (np.where(valid,self.height[i,j],np.nan),
                np.where(valid,self.labels[i,j],0), np.where(valid,self.margin[i,j],-.5))


def contacts(surface, sole, center, load):
    height, ids, margin = surface.query(center[...,:2])
    loaded = (load>=12.) & (ids>0) & (np.abs(center[...,2]-height)<.047)
    _, foot_ids, foot_margin = surface.query(sole[...,:2])
    return loaded, ids, margin, foot_ids, foot_margin


def first_error(d, surface, replan_frames=4):
    soles, center = d['sole4'], d['contact_world']
    p = soles.mean(axis=2)
    loads = d['foot_contact_force4'].reshape(len(soles),2,2).sum(axis=2)
    loaded, ids, margin, foot_ids, foot_margin = contacts(surface,soles,center,loads)
    results = []
    last = len(soles)-1
    tilt = np.degrees(np.arccos(np.clip(-d['state'][:,60],-1,1)))
    for f in range(2):
        above = loaded[:,f]
        gaps = np.sum(foot_ids[:,f]==0,axis=1)
        fell_into_gap = (gaps>=3)&(p[:,f,2]<-.065)&(p[:,f,0]>surface.tile[0]+.86)
        lift = None
        first = None
        stable = None
        air = 0
        for k in range(10,len(soles)):
            if above[k]:
                if air>=4 or first is None:
                    first = k
                    stable = None
                air = 0
                if k>=first+3 and above[k-3:k+1].all():
                    if stable is None and margin[k-3:k+1,f].min()>=.025 and (gaps[k-3:k+1]<=1).all():
                        stable = k-3
            else:
                air+=1
                if air==4:
                    lift = k-3
                if not fell_into_gap[k]:
                    continue
                prior = k-air
                if prior>=0 and air<=13 and stable is not None and stable>=prior-13:
                    delta = np.linalg.norm(soles[prior,f,:,:2]-soles[stable,f,:,:2],axis=-1)
                    if delta.min()>=.030:
                        results.append((k,f, 'loaded_then_slipped',stable, first, float(delta.min())))
                        break
                if prior>=0 and air<=10 and first is not None and (
                    margin[prior,f] <= .032 or np.max(gaps[first:prior+1])>=2):
                    if p[prior,f,0]>=surface.tile[0]+.85 and p[k,f,0]-p[prior,f,0]<.195:
                        results.append((k,f,'edge_then_lost_support',min(first,k), first,None))
                        break
                if lift is not None and air>=4:
                    motion = np.linalg.norm(p[k,f,:2]-p[lift,f,:2])
                    if motion>=.07:
                        results.append((k,f,'gap_without_top_contact',lift,None,None))
                        break
        # Brief edge support with no subsequent stable landing before the fall.
        if not any(row[1]==f for row in results) and bool(d['native_termination'][-1]):
            for k in range(max(14,last-22),last-3):
                if (p[k,f,0]<surface.tile[0]+.88 or not above[k] or above[k-1] or
                        margin[k,f]>.027 or gaps[k]<2 or tilt[last]-tilt[k]<9.):
                    continue
                if not np.any(above[k+5:] & (margin[k+5:,f]>.04)):
                    results.append((k,f,'edge_then_lost_support',k,k,None))
                    break
    if not results:
        return None
    error,foot,kind,reference,contact,slide = min(results)
    # Find the swing that generated this landing and the last replanning tick
    # before lift-off.
    lift = reference
    if kind!='gap_without_top_contact':
        above = loaded[:,foot]
        cursor = int(contact)
        while cursor>10 and above[cursor-1] and cursor>reference-16:
            cursor-=1
        while cursor>10 and not above[cursor-1] and cursor>reference-42:
            cursor-=1
        lift = cursor
    start = int(d['bootstrap'])
    anchor = start + (lift-1-start)//replan_frames*replan_frames
    if anchor<max(start,9) or error-anchor<3:
        return None
    support = np.flatnonzero(loaded[:lift,foot])
    terminal_lag = last-error
    return dict(event=int(error), foot=int(foot), type=kind, lift=int(lift), anchor=int(anchor),
                contact_frame=None if contact is None else int(contact), terminal_lag_frames=int(terminal_lag),
                prior_stone=int(ids[support[-1],foot]) if len(support) else 0,
                slide_m=slide, sole_at_error=p[error,foot].tolist(),
                margin_at_contact_m=None if contact is None else float(margin[contact,foot]),
                visual_indices=selected_frames(d,anchor).tolist())


def selected_frames(d, anchor):
    when = float(anchor)*.02
    available = d['depth_available_time']
    times = d['depth_time']
    quality = d['ratio']
    upto = np.searchsorted(available,when+1e-7,side='right')
    choices = [i for i in range(max(0,upto-5),upto) if quality[i]>=.1]
    assert upto>=4
    if len(choices)<4:
        return np.arange(upto-4,upto)
    nearest = choices[-1]
    return np.array(sorted([nearest]+sorted(choices[:-1],key=lambda i:quality[i]-.1*(when-times[i])*30,
                                          reverse=True)[:3]))


def prepare(root):
    terrain, = root.glob('*/terrain.npz')
    surface = Surface(terrain)
    rows = []
    for path in sorted(terrain.parent.glob('episode_*.trace.npz')):
        eid = int(path.name.split('.')[0].split('_')[-1])
        with np.load(path) as d:
            error = first_error(d,surface)
            row = dict(env=eid, trace=str(path), frames=len(d['time']), terminated=bool(d['native_termination'][-1]),
                       distance_m=float(d['post_root_pos'][-1,0]-d['root_state'][0,0]), error=error)
        rows.append(row)
    (root/'anchors.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(root,[(r['env'],None if not r['error'] else (r['error']['type'],r['error']['anchor'],r['error']['event']))
                for r in rows],flush=True)
