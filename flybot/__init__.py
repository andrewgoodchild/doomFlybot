"""Housekeeping for every `python -m flybot.*` process. It touches no number.

1. Python's temp files go to ext/tmp (on the Scratch volume), not to the main disk.
2. Metal leaves empty folders, $(getconf DARWIN_USER_TEMP_DIR)/com.apple.MetalPerformanceShadersGraph/mpsgraph-<pid>-*,
   on the main disk, never removes them and ignores TMPDIR. On 2026-12-28 that folder held some 34 million of them from
   all projects and the machine hung at login. Each process removes its own at exit; a killed process leaves its behind.
   The same code as a sibling project's.
"""
import atexit
import os
import sys
import tempfile
import time
from pathlib import Path

_TMP = Path(__file__).resolve().parents[1] / 'ext/tmp'
if _TMP.is_dir():                                       # False when Scratch is not mounted: the link then points nowhere
    os.environ['TMPDIR'] = f'{_TMP.resolve()}/'
    tempfile.tempdir = None


def _remove_own_metal_folders(limit=20.0):
    if 'torch' not in sys.modules:
        return
    try:
        base = os.path.join(os.confstr(65537), 'com.apple.MetalPerformanceShadersGraph')    # _CS_DARWIN_USER_TEMP_DIR
        mine, end = f'mpsgraph-{os.getpid()}-', time.monotonic() + limit
        names = []
        with os.scandir(base) as entries:
            for e in entries:
                if e.name.startswith(mine):
                    names.append(e.path)
                if time.monotonic() > end:              # millions of other processes' folders: give up, do not hang
                    break
        for path in names:
            try:
                os.rmdir(path)                          # only ever removes an empty folder
            except OSError:
                pass
    except (OSError, ValueError, TypeError):
        pass


atexit.register(_remove_own_metal_folders)
