# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Seccomp startup probe tests for the CPU profiler."""

import ctypes
import errno
import logging
import subprocess
import sys
import threading
import unittest

from googlecloudprofiler import client

if sys.platform.startswith('linux'):
  from googlecloudprofiler import cpu_profiler
  from tests import _profiler_test


def _run_seccomp_probe(err_code=errno.EPERM):
  """Installs a seccomp filter blocking process_vm_readv and verifies fallback."""
  _profiler_test.block_process_vm_readv(err_code)

  reason = cpu_profiler.unsupported_reason()
  expected_detail = (
      f'errno={err_code}' if err_code != 0 else 'returned unexpected data'
  )
  assert (
      reason and 'process_vm_readv' in reason and expected_detail in reason
  ), f'Unexpected reason for err={err_code}: {reason!r}'

  records = []

  class _LogCaptureHandler(logging.Handler):

    def emit(self, record):
      records.append(record)

  client.retrieve_gce_metadata = lambda _: None
  client.logger.addHandler(_LogCaptureHandler())
  c = client.Client()
  c.config(
      project_id='proj',
      service='svc',
      service_version='1.0',
      disable_cpu_profiling=False,
      disable_wall_profiling=False,
      period_ms=10,
      discovery_service_url=None,
  )
  assert 'CPU' not in c._profilers, f'CPU should be disabled: {c._profilers}'
  assert 'WALL' in c._profilers, f'WALL should stay enabled: {c._profilers}'
  assert any(
      r.levelno >= logging.ERROR and 'process_vm_readv' in r.getMessage()
      for r in records
  ), records

  # Disabling wall profiling leaves no enabled profiling modes.
  try:
    c_cpu_only = client.Client()
    c_cpu_only.config(
        project_id='proj',
        service='svc',
        service_version='1.0',
        disable_cpu_profiling=False,
        disable_wall_profiling=True,
        period_ms=10,
        discovery_service_url=None,
    )
    raise AssertionError('Expected ValueError when no profiler mode remains')
  except ValueError:
    pass

  # Direct profiling after seccomp is installed records [Unknown] safely.
  stop = threading.Event()

  def spin():
    x = 0
    while not stop.is_set():
      x += 1

  worker = threading.Thread(target=spin, daemon=True)
  worker.start()
  try:
    traces = cpu_profiler.CPUProfiler(period_ms=1)._profile(100_000_000)
  finally:
    stop.set()
    worker.join(timeout=5)
  assert traces == {(('[Unknown]', '', 0),): sum(traces.values())}, traces
  print('SECCOMP_DISABLE_OK')


def _run_pr_set_dumpable_probe():
  """Verifies PR_SET_DUMPABLE(0) still allows process_vm_readv on self."""
  libc = ctypes.CDLL(None, use_errno=True)
  pr_set_dumpable = 4
  if libc.prctl(pr_set_dumpable, 0, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), 'prctl(PR_SET_DUMPABLE, 0) failed')
  reason = cpu_profiler.unsupported_reason()
  assert reason is None, f'Expected self-read allowed with dumpable=0: {reason}'
  print('DUMPABLE_OK')


class TestSeccompProbe(unittest.TestCase):

  def _run_subprocess(self, snippet, expected_marker):
    result = subprocess.run(
        [sys.executable, '-X', 'faulthandler', '-c', snippet],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    self.assertEqual(
        result.returncode,
        0,
        f'Subprocess failed (rc={result.returncode}):\n'
        f'STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}',
    )
    self.assertIn(expected_marker, result.stdout)

  @unittest.skipUnless(
      sys.platform.startswith('linux'),
      'Seccomp test requires Linux',
  )
  def test_seccomp_blocks_process_vm_readv(self):
    """Verifies CPU profiling degrades gracefully if process_vm_readv is blocked.

    Older container runtimes (Docker < 23.0, containerd < 1.7) and restrictive
    custom seccomp profiles block process_vm_readv with EPERM or ENOSYS (or
    return 0 on SECCOMP_RET_ERRNO | 0). Without the startup probe, SafeRead
    would silently fail on every sample and produce 100% [Unknown] CPU profiles;
    this verifies we instead log an error and disable CPU profiling while
    keeping wall profiling active, and that direct profiling after a seccomp
    filter is installed does not crash.
    """
    for err_code in (errno.EPERM, errno.ENOSYS, 0):
      with self.subTest(err_code=err_code):
        self._run_subprocess(
            'from tests.seccomp_test import _run_seccomp_probe; '
            f'_run_seccomp_probe({err_code})',
            'SECCOMP_DISABLE_OK',
        )

  @unittest.skipUnless(
      sys.platform.startswith('linux'),
      'Seccomp test requires Linux',
  )
  def test_pr_set_dumpable_zero(self):
    """Verifies PR_SET_DUMPABLE(0) still allows self process_vm_readv."""
    self._run_subprocess(
        'from tests.seccomp_test import _run_pr_set_dumpable_probe; '
        '_run_pr_set_dumpable_probe()',
        'DUMPABLE_OK',
    )


if __name__ == '__main__':
  unittest.main()
