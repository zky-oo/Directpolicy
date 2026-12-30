"""Produce an isolated, single-file R8 candidate. Never edit the input or any service."""
import argparse
import ast
import difflib
import hashlib
import textwrap
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SIM = REPO / 'g1_waist_heightmap_20261201/plan_b_pointmap/pointmap_sparse.py'
TRIM = REPO / 'r7_review_20261225/approach.py'
PINS = {
    'orin': '840930e18954dc0b296cf1e4405e6c93a8a8bca9da1e3a56a14f062490a1f3f9',
    'train': 'b44c42b5817e7e8a201aecd4dc45438ffc93b1b342c5b7c392962926bf40f05d',
    'trim': 'd0b53c4a91da2567aed9a6f0d752a5a09ca99ed75e8bbd682fca1e48eaaa1bc8',
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_pinned(path, name):
    data = path.read_bytes()
    if digest(data) != PINS[name]:
        raise ValueError('Review changed source before rebuilding: ' + str(path))
    return data.decode()


def verify_stance(device, train):
    def selected_ast(path):
        return ast.dump(next(n for n in ast.parse(path.read_text()).body
                             if isinstance(n, ast.ClassDef) and n.name == 'StanceFootOdometry'))
    if digest(device.read_bytes()) != 'fb14c66aa5bd6c5f814766c691ec03a05e373a8f562153124b6b481a26a7c504':
        raise ValueError('unreviewed device fallback')
    if digest(train.read_bytes()) != 'a7838fb6bb3c8929e9d2b703b7d8ac66b433592fa4caa3db269addfe75600f27':
        raise ValueError('unreviewed training odometry')
    if selected_ast(device) != selected_ast(train):
        raise ValueError('stance odometry implementation mismatch')


def build(orin, sim, trim):
    # Extract the exact constant replacement installed by approach.trim_cache().
    fn = next(n for n in ast.parse(trim).body
              if isinstance(n, ast.FunctionDef) and n.name == 'trimmed_add_depth')
    edits = {st.targets[0].id: ast.literal_eval(st.value) for st in fn.body
             if isinstance(st, ast.Assign) and st.targets[0].id in ('old', 'new')}
    selector = sim[sim.index('KEYFRAME_DIST_M ='):sim.index('def project_capture_np(')]
    queue = sim[sim.index('        latest = (captured,'):sim.index('    def observe(')]
    old = textwrap.indent(edits['old'], '    ')
    if queue.count(old) != 1:
        raise ValueError('training cache patch did not match exactly once')
    eviction = textwrap.indent(edits['new'], '    ')
    eviction = eviction.replace(')>64', ') > 64').replace(']<=distance-KEYFRAME_DIST_M[0]+1e-9',
                                                              '] <= distance - KEYFRAME_DIST_M[0] + 1e-9')
    queue = queue.replace(old, eviction)
    note = ('# R8 training selects by distance first. Only the network age feature is clipped.\n'
            '# The latest-frame freshness guard lives in the sensor runtime.\n')
    candidate = (orin[:orin.index('KEYFRAME_DIST_M =')] + note + selector
                 + orin[orin.index('def align_np('):orin.index('        latest = (captured,')]
                 + queue + orin[orin.index('    def query('):])
    # The device already runs the same stance estimator each tick as a fallback.
    # Keep ESKF for rigid transforms, but use the training path length for lookup.
    old_distance = '        distance = math.hypot(dx, dy)'
    if candidate.count(old_distance) != 1:
        raise ValueError('review the distance input')
    candidate = candidate.replace(old_distance,
        '        # R8 indexed the depth cache by stance travel. Keep external pose for alignment.\n'
        '        distance = math.hypot(fb_odom[1][0], fb_odom[1][1])')
    compile(candidate, 'pointmap_sparse.py', 'exec')
    return candidate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('original', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--sim', type=Path, default=SIM)
    ap.add_argument('--trim', type=Path, default=TRIM)
    args = ap.parse_args()
    original = read_pinned(args.original, 'orin')
    verify_stance(args.original.with_name('local_heightmap.py'), args.sim.parent.parent/'local_heightmap.py')
    candidate = build(original, read_pinned(args.sim, 'train'), read_pinned(args.trim, 'trim'))
    args.out.mkdir(parents=True, exist_ok=True)
    patch = ''.join(difflib.unified_diff(original.splitlines(True), candidate.splitlines(True),
                                         'a/pointmap_sparse.py', 'b/pointmap_sparse.py'))
    for name, data in [('pointmap_sparse.py', candidate), ('pointmap_sparse.patch', patch)]:
        out = args.out / name
        if out.resolve() == args.original.resolve() or out.is_symlink():
            raise ValueError('Use an isolated output directory')
        if out.exists() and out.read_text() != data:
            raise FileExistsError(out)
        if not out.exists():
            with out.open('x') as f:
                f.write(data)
        print(digest(out.read_bytes()), out)


if __name__ == '__main__':
    main()
