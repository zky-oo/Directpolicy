"""Emit an offline candidate diff. The archived source and live robot are never modified."""
import difflib
from pathlib import Path

HERE=Path(__file__).resolve().parent
PATH=Path("audits/deployment_20261214/snapshots/G1-1214-independent-review/candidate/runtime.py")


def build(lateral_gain=0.):
    original=(HERE.parent/PATH).read_text()
    core=(HERE/'heading.py').read_text()
    core=core[core.index("def course_command"):core.index("class ForwardProgress")]+core[core.index("class HeadingHold"):]
    edited=original.replace("class Policy:",core+"\n\nclass Policy:")
    edited=edited.replace("            self.session=token",
        """            self.session=token
            self.course=HeadingHold({})""".format(repr(lateral_gain)))
    edited=edited.replace("            self.pose_ring.append((stamp,pose))",
        """            self.pose_ring.append((stamp,pose))
            raw_cmd=cmd.copy()
            cmd=self.course.step(raw_cmd,tracker.yaw_o,external_odom is not None,tracker.pos_o)
            self.course_sample=(stamp,raw_cmd,cmd.copy(),tracker.yaw_o,self.course.reference,self.course.active)""")
    return original,edited


def cache_source():
    base=HERE.parent/PATH.with_name('pointmap_sparse.py')
    text=base.read_text()
    patch=(base.parent.parent/'pointmap-cache.patch').read_text().splitlines()[3:]
    before='\n'.join(l[1:] for l in patch if l.startswith((' ','-')))
    after='\n'.join(l[1:] for l in patch if l.startswith((' ','+')))
    assert text.count(before)==1
    return text,text.replace(before,after)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--lateral-gain',type=float,default=0.)
    parser.add_argument('--trim',action='store_true')
    opt=parser.parse_args()
    old,new=build(opt.lateral_gain)
    patch=difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+str(PATH),'b/'+str(PATH))
    print(''.join(patch),end='')
    if opt.trim:
        old,new=cache_source()
        path=str(PATH.with_name('pointmap_sparse.py'))
        print(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+path,'b/'+path)),end='')
