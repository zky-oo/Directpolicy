"""Explicit Orin camera switch, verification and rollback. Never starts the FSM.
Run only from the dedicated native_depth/clock_v1 directory on this robot.
"""
from pathlib import Path
import hashlib, json, os, struct, subprocess, sys, time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
SERVICE='g1-hiking-camera.service'
DROP=Path.home()/('.config/systemd/user/'+SERVICE+'.d/92-r8-device-clock.conf')
EXE=HERE/'g1_depth_camera'
BASE=HERE.parent/'g1_depth_camera'
START=ROOT.parent/'hiking/start_camera.sh'
CUSTOM=HERE/'start_camera.sh'
LIVE=Path('/dev/shm/g1_native_depth/frame.bin')
STATUS=Path('/dev/shm/g1_diffusion_20261124/status.json')
EXPECTED='[Service]\nExecStart=\nExecStart='+str(CUSTOM)+'\n'
ORIGINAL='21c148e2f0a0149ce10ffc04610bb74f579dd5403b1fd0923e543d336ec59dab'
LAUNCHER='05f1fb46a1e132094b96a77e4542a9300b147263c88313f69755b98dee86007c'
HEADER=struct.Struct('<8sQHHffff')


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def service(*args): return subprocess.check_output(['systemctl','--user',*args],text=True,timeout=20).strip()
def idle():
    if subprocess.run(['pgrep','-x','g1_ctrl'],stdout=subprocess.DEVNULL).returncode!=1:
        raise RuntimeError('controller running or unknown')
def check_original():
    if HERE.name!='clock_v1' or HERE.parent.name!='native_depth': raise RuntimeError('wrong location')
    if sha(START)!=LAUNCHER or sha(BASE)!=ORIGINAL: raise RuntimeError('unexpected original')
    if DROP.is_symlink() or (DROP.exists() and DROP.read_text()!=EXPECTED): raise RuntimeError('unrelated override')
def pid():
    return int(service('show',SERVICE,'-p','MainPID','--value'))
def running():
    return Path('/proc',str(pid()),'exe').resolve()
def current():
    return json.loads(STATUS.read_bytes())
def restart():
    idle()
    service('daemon-reload')
    idle()
    service('restart',SERVICE)
def launch_text():
    s=START.read_text()
    old='exec "'+str(BASE)+'"'
    if s.count(old)!=1: raise RuntimeError('unknown launcher')
    return s.replace(old,'exec "'+str(EXE)+'" --ros-args -p device_midpoint_clock:=true')
def rollback():
    idle(); check_original()
    if DROP.exists(): DROP.unlink()
    restart()
    end=time.monotonic()+16
    while time.monotonic()<end:
        if running()==BASE and service('is-active',SERVICE)=='active':
            print('Original camera active',pid(),flush=True); return
        time.sleep(.2)
    raise RuntimeError('original executable did not return')
def verify(seconds):
    end=time.monotonic()+22
    while time.monotonic()<end:
        s=current()
        if (running()==EXE and s.get('ready') and s.get('sensor_ready') and not s.get('error')
                and LIVE.exists() and 0<time.monotonic_ns()-HEADER.unpack(LIVE.open('rb').read(36))[1]<68000000):
            break
        time.sleep(.2)
    else: raise RuntimeError('camera failed to become ready')
    begin=time.monotonic()
    ready=0; rows=[]; key=None; last_check=0
    newpid=pid(); before=current()
    while time.monotonic()-begin<seconds:
        info=LIVE.stat()
        seen=info.st_ino,info.st_mtime_ns
        if seen!=key:
            key=seen
            with LIVE.open('rb') as f:
                magic,stamp,width,height,fx,fy,cx,cy=HEADER.unpack(f.read(36))
            now=time.monotonic_ns()
            if (magic!=b'G1DPDEP1' or (width,height)!=(480,270) or
                info.st_size!=259236 or abs(fx-245.432)>.01 or abs(fy-245.432)>.01 or
                abs(cx-233.463)>.01 or abs(cy-135.397)>.01):
                raise RuntimeError('unexpected camera contract')
            rows.append((stamp,now))
            if stamp>now or now-stamp>100000000 or (len(rows)>1 and stamp<=rows[-2][0]):
                raise RuntimeError('future, stale or backward stamp')
        if time.monotonic()-last_check>=.5:
            s=current()
            if not s['ready'] or not s['sensor_ready'] or s['error'] or s['pid']!=before['pid']:
                raise RuntimeError('runtime rejected depth or changed')
            ready+=1; last_check=time.monotonic()
        time.sleep(.0015)
    stamp,rx=np.asarray(rows,dtype=np.int64).T
    after=current()
    gaps=np.diff(stamp)*1e-6; age=(rx-stamp)*1e-6
    hz=(len(rx)-1)*1e9/(rx[-1]-rx[0])
    summary=dict(duration_s=seconds,rows=len(rows),hz=round(float(hz),4),healthy_samples=ready,
        pid=pid(),image=sha(EXE),runtime_pid=after['pid'],ready=after['ready'],
        sensor_ready=after['sensor_ready'],error=after['error'],actions=after['actions'],
        counters={k:after[k]-before[k] for k in ('depth_received','native_deferred','native_retried','native_future_rejected')},
        quantiles=['min','p05','p50','p95','p99','max'],
        age_ms=np.percentile(age,[0,5,50,95,99,100]).round(4).tolist(),
        interval_ms=np.percentile(gaps,[0,5,50,95,99,100]).round(4).tolist(),
        gaps_over_50=int(np.sum(gaps>50.)),ready_file=STATUS.with_name('ready.bin').exists())
    print(json.dumps(summary),flush=True)
    if (not 29.2<hz<30.8 or max(gaps)>70. or np.percentile(age,99)>42.
        or newpid!=pid() or running()!=EXE or after['pid']!=before['pid']
        or not after['sensor_ready'] or not after['ready'] or after['error'] or not summary['ready_file']
        or summary['counters']['native_deferred'] or summary['counters']['native_future_rejected']):
        raise RuntimeError('camera health criteria failed')
def activate():
    check_original(); idle()
    if DROP.exists() or service('show',SERVICE,'-p','DropInPaths','--value') or running()!=BASE:
        raise RuntimeError('unexpected service state')
    if sha(EXE)!=(HERE/'SHA256').read_text().strip(): raise RuntimeError('unverified candidate')
    if CUSTOM.exists() and CUSTOM.read_text()!=launch_text(): raise RuntimeError('unexpected launcher')
    if not CUSTOM.exists():
        with CUSTOM.open('x') as f: f.write(launch_text())
        CUSTOM.chmod(0o750)
    subprocess.run(['bash','-n',str(CUSTOM)],check=True)
    print(json.dumps(dict(previous_pid=pid(),status=current())),flush=True)
    DROP.parent.mkdir(mode=0o700,exist_ok=True)
    idle()
    with DROP.open('x') as f: f.write(EXPECTED)
    try:
        restart()
        time.sleep(3)
        verify(18)
    except BaseException:
        rollback()
        raise

if __name__=='__main__':
    if sys.argv[1:]==['activate']: activate()
    elif sys.argv[1:]==['rollback']: rollback()
    elif sys.argv[1:]==['verify']: verify(90)
    else: raise SystemExit('choose activate, verify, or rollback')
