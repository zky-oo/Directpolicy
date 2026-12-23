"""Keep experiments and dependencies from writing outside the Wave 2 directory."""
import ctypes
import os
from pathlib import Path
import platform
import runpy
import sys
import tempfile

ROOT = Path(__file__).resolve().parent

EXECUTE = 1 << 0
WRITE_FILE = 1 << 1
READ_FILE = 1 << 2
READ_DIR = 1 << 3
REFER = 1 << 13
TRUNCATE = 1 << 14
READ_ACCESS = EXECUTE | READ_FILE | READ_DIR


class Ruleset(ctypes.Structure):
    _fields_ = [('handled_access_fs', ctypes.c_uint64)]


class PathRule(ctypes.Structure):
    _pack_ = 1
    _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int32)]


def landlock():
    if platform.machine() != 'x86_64':
        raise RuntimeError('Landlock system call numbers require x86_64')
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def syscall(number, *args):
        result = libc.syscall(number, *args)
        if result < 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        return result

    abi = syscall(444, ctypes.c_void_p(), 0, 1)
    # ABI 3 controls open-with-truncation and truncate(2).
    if abi < 3:
        raise RuntimeError('Landlock ABI 3 or newer is required')
    access = (TRUNCATE << 1) - 1
    rules = Ruleset(access)
    fd = syscall(444, ctypes.byref(rules), ctypes.sizeof(rules), 0)

    def allow(path, permissions):
        path_fd = os.open(str(path), os.O_PATH | os.O_CLOEXEC)
        try:
            rule = PathRule(permissions, path_fd)
            syscall(445, fd, 1, ctypes.byref(rule), 0)
        finally:
            os.close(path_fd)

    try:
        # Grant reads by top-level subtree so the system /tmp is outside the allowlist.
        for entry in Path('/').iterdir():
            if entry.name != 'tmp' and not entry.is_symlink():
                allow(entry, READ_ACCESS if entry.is_dir() else READ_FILE | EXECUTE)
        allow(ROOT, access)
        # CUDA names its own helper threads through procfs.
        allow(Path("/proc/self/task"), WRITE_FILE | TRUNCATE)
        # Device operations and IPC use the container's device namespace.
        for path in [Path('/dev/null'), *Path('/dev').glob('nvidia*')]:
            allow(path, READ_ACCESS | WRITE_FILE if path.is_dir() else READ_FILE | WRITE_FILE)
        if Path('/dev/shm').is_dir():
            allow(Path('/dev/shm'), access)
        if libc.prctl(38, 1, 0, 0, 0):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        syscall(446, fd, 0)
    finally:
        os.close(fd)
    return abi


def setup():
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    if gpu not in {'0', '1', '2'}:
        raise RuntimeError('Expected exactly one pinned physical GPU')
    runtime = ROOT / 'runtime'
    settings = {
        'TMPDIR': runtime / 'temporary',
        'TMP': runtime / 'temporary',
        'TEMP': runtime / 'temporary',
        'MPLCONFIGDIR': runtime / 'mpl',
        'XDG_CACHE_HOME': runtime / ('xdg_' + gpu),
        'XDG_CONFIG_HOME': runtime / 'config',
        'WARP_CACHE_DIR': runtime / ('warp_' + gpu),
        'TORCH_EXTENSIONS_DIR': runtime / 'torch_extensions',
        'CUDA_CACHE_PATH': runtime / ('xdg_' + gpu) / 'cuda',
        'HOME': runtime / 'home',
    }
    for name, path in settings.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    tempfile.tempdir = 'runtime/temporary'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    os.chdir(ROOT)
    return landlock()


def main():
    abi = setup()
    if sys.argv[1:] == ['--verify']:
        import errno
        protected = ROOT.parent / 'plan_b_pointmap' / 'run_3090.sh'
        try:
            # Open without truncating or writing. This must fail.
            fd = os.open(str(protected), os.O_WRONLY)
        except OSError as error:
            if error.errno != errno.EACCES:
                raise
        else:
            os.close(fd)
            raise RuntimeError('Protected source allowed a writable open')
        with tempfile.TemporaryFile() as handle:
            handle.write(b'wave2')
        print('Landlock ABI {} verified, protected write denied, private temp usable'.format(abi))
        return
    target = Path(sys.argv[1]).resolve(strict=True)
    if target.parent != ROOT:
        raise ValueError('Only Wave 2 scripts can be launched')
    sys.argv = [str(target), *sys.argv[2:]]
    sys.path.insert(0, str(ROOT))
    runpy.run_path(str(target), run_name='__main__')


if __name__ == '__main__':
    main()
