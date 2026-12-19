"""Disk reserves and GPU checks for Route 1."""
import shutil
import subprocess


def disk_guard():
    for path, required in (("/", 1048576 * 1024), ("/data/g1_stairs_work", 10 * 2**30)):
        free = shutil.disk_usage(path).free
        if free < required:
            raise RuntimeError("{} has {} bytes available, requires {}".format(path, free, required))


def gpu_guard(index):
    disk_guard()
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.free",
                                    "--format=csv,noheader"], text=True)
    print(rows.strip(), flush=True)
    free = {int(row.split(",")[0]): int(row.split(",")[3].split()[0]) for row in rows.splitlines()}
    if index not in (0, 1) or free[index] < 4000:
        raise RuntimeError("Dedicated GPU unavailable: {}".format(index))


disk_guard()
