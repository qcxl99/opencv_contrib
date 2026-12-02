#!/usr/bin/env python3
# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.
# Copyright 2026, The FlagOS Contributors.

import fcntl
import os
import runpy
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch


def check_budget(cache, prune, entries, tree_bytes):
    def bucket(name, size, modified):
        path = cache / name
        path.mkdir()
        (path / "data").write_bytes(b"x" * size)
        os.utime(path, (modified, modified))
        return path

    old = bucket("a" * 64, 700, 30)
    newer = bucket("b" * 64, 700, 40)
    protected = bucket("c" * 64, 700, 50)
    quarantine = bucket(".bad-" + "e" * 64 + "-1", 700, 40)
    intermediate = bucket(".triton", 1800, 50)
    foreign = bucket("unrelated", 10000, 0)
    prune(str(cache), 2000, str(protected))
    assert not quarantine.exists() and not intermediate.exists()
    assert not old.exists() and newer.exists() and protected.exists()
    assert (foreign / "data").stat().st_size == 10000
    assert sum(tree_bytes(entry.path) for entry in entries(str(cache))) == 1400


def check_writer_exclusion(helper, cache):
    path = cache / ".cache.lock"
    command = (
        "import runpy,sys\n"
        "api=runpy.run_path(sys.argv[1])\n"
        "print('started',flush=True)\n"
        "with api['cache_writer'](sys.argv[2]): print('locked',flush=True)\n"
    )
    with path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        with subprocess.Popen([sys.executable, "-B", "-c", command, helper, str(cache)],
                              stdout=subprocess.PIPE, text=True) as child:
            assert child.stdout.readline().strip() == "started"
            try:
                child.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
            else:
                raise AssertionError("writer did not wait for the reader")
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
            output, _ = child.communicate(timeout=10)
            assert child.returncode == 0 and output.strip() == "locked"


def check_receipt_budget(cache, api):
    def identify(backend, stamps):
        assert backend == "cuda"
        stamps["compiler"] = "x" * 320
        return "a" * 64

    with patch.dict(api["identify_request"].__globals__, {"checked_toolchain_identity": identify}):
        with patch.dict(os.environ, {"OPENCV_TRITON_CACHE_MAX_BYTES": "128"}):
            result = api["identify_request"]({"backend": "cuda", "cache_dir": str(cache), "receipt_key": "b" * 64})
        assert result["status"] == "identified"
        assert not (cache / ".toolchain").exists()
        with patch.dict(os.environ, {"OPENCV_TRITON_CACHE_MAX_BYTES": "550"}):
            for key in ("b" * 64, "c" * 64):
                api["identify_request"]({"backend": "cuda", "cache_dir": str(cache), "receipt_key": key})
        assert sum(api["tree_bytes"](entry.path) for entry in api["cache_entries"](cache)) <= 550
        assert (cache / ".cache-budget").read_text() == "550"


def main():
    helper = sys.argv[1]
    api = runpy.run_path(helper)
    with tempfile.TemporaryDirectory(prefix="triton-cache-controls-") as directory:
        cache = Path(directory)
        check_budget(cache, api["prune_cache"], api["cache_entries"], api["tree_bytes"])
        check_writer_exclusion(helper, cache)
    with tempfile.TemporaryDirectory(prefix="triton-receipt-controls-") as directory:
        check_receipt_budget(Path(directory), api)
    print("PASS: disk cache reader exclusion, high/low watermarks, quarantine, intermediates and receipts")


if __name__ == "__main__":
    main()
