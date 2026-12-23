import shutil
import subprocess

RESERVE = 13 * 2**29


def space(extra=0, report=True):
    if report:
        subprocess.run(['df', '-h', '/var/tmp'], check=True)
    free = shutil.disk_usage('/var/tmp').free
    if free < RESERVE + extra:
        raise RuntimeError('Disk reserve reached: {} bytes free, {} bytes required'.format(
            free, RESERVE + extra))
    return free
