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
"""Frame-churn stress tests and line-number accuracy tests for CPUProfiler.

Exercises the SIGPROF frame walker under high-frequency (1ms) sampling during
rapid asyncio coroutine and generator creation/teardown, and verifies deferred
report-time line-number resolution.
"""

import asyncio
import contextlib
import gc
import inspect
import json
import os
import re
import subprocess
import sys
import textwrap
import threading
import unittest
import weakref

from googlecloudprofiler import cpu_profiler


def _has_subsequence(trace, names):
  """Returns True if `names` (leaf-to-root) appear in order in `trace`."""
  it = iter(frame[0] for frame in trace)
  return all(name in it for name in names)


def _deep_recurse(depth):
  if depth == 0:
    total = 0
    for i in range(2000):
      total += i * i
    return total
  return _deep_recurse(depth - 1)


def _hot_line_target(stop_event):
  total = 0
  while not stop_event.is_set():
    for i in range(10000):
      total += i * i
  return total


class TestStressAndAccuracy(unittest.TestCase):

  def test_asyncio_frame_churn(self):
    """High-frequency SIGPROF under rapid asyncio task churn does not crash."""
    stop = threading.Event()

    async def leaf(n):
      return n + 1

    async def driver():
      while not stop.is_set():
        tasks = [asyncio.create_task(leaf(i)) for i in range(50)]
        await asyncio.gather(*tasks)

    def run_loop():
      asyncio.run(driver())

    worker = threading.Thread(target=run_loop)
    worker.start()
    try:
      profiler = cpu_profiler.CPUProfiler(period_ms=1)
      traces = profiler._profile(1 * 1000 * 1000 * 1000)
    finally:
      stop.set()
      worker.join(timeout=5)

    self.assertTrue(traces)
    self.assertFalse(worker.is_alive())
    sampled_funcs = {name for trace in traces for name, _, _ in trace}
    self.assertTrue(
        sampled_funcs & {'driver', 'leaf', 'run_loop'},
        f'Expected real asyncio frames in traces, got: {sampled_funcs}',
    )

  def test_generator_teardown_churn(self):
    """Rapid generator creation/teardown under 1ms SIGPROF does not crash."""
    stop = threading.Event()

    def tiny_gen(depth):
      if depth > 0:
        yield from tiny_gen(depth - 1)
      yield depth

    def run_gens():
      while not stop.is_set():
        g = tiny_gen(12)
        next(g)
        g.close()

    worker = threading.Thread(target=run_gens)
    worker.start()
    try:
      profiler = cpu_profiler.CPUProfiler(period_ms=1)
      traces = profiler._profile(1 * 1000 * 1000 * 1000)
    finally:
      stop.set()
      worker.join(timeout=5)

    self.assertTrue(traces)
    self.assertFalse(worker.is_alive())
    sampled_funcs = {name for trace in traces for name, _, _ in trace}
    self.assertTrue(
        sampled_funcs & {'tiny_gen', 'run_gens'},
        f'Expected real generator frames in traces, got: {sampled_funcs}',
    )

  def test_line_number_accuracy(self):
    """Deferred line resolution reports accurate lines within hot functions."""
    lines, start_line = inspect.getsourcelines(_hot_line_target)
    end_line = start_line + len(lines) - 1

    stop = threading.Event()
    worker = threading.Thread(target=_hot_line_target, args=(stop,))
    worker.start()
    try:
      profiler = cpu_profiler.CPUProfiler(period_ms=5)
      traces = profiler._profile(1 * 1000 * 1000 * 1000)
    finally:
      stop.set()
      worker.join(timeout=5)

    matched_lines = set()
    for trace in traces:
      for name, _, lineno in trace:
        if name == '_hot_line_target':
          matched_lines.add(lineno)

    self.assertFalse(worker.is_alive())
    self.assertTrue(matched_lines, 'Expected samples inside _hot_line_target')
    for lineno in matched_lines:
      self.assertGreaterEqual(lineno, start_line)
      self.assertLessEqual(lineno, end_line)
    # `total += i * i` is at start_line + 4; asserting it catches 2x byte-offset
    # vs instruction-index regressions.
    self.assertIn(
        start_line + 4,
        matched_lines,
        f'Expected hot loop line {start_line + 4}, got: {matched_lines}',
    )

  def _profile_workers(self, targets, duration_ns=500_000_000, period_ms=1):
    stop = threading.Event()
    errors = []

    def wrap(fn):
      try:
        fn(stop)
      except BaseException as exc:  # pylint: disable=broad-except
        errors.append(exc)

    threads = [threading.Thread(target=wrap, args=(fn,)) for fn in targets]
    for t in threads:
      t.start()
    try:
      profiler = cpu_profiler.CPUProfiler(period_ms=period_ms)
      traces = profiler._profile(duration_ns)
    finally:
      stop.set()
      for t in threads:
        t.join(timeout=10)
    self.assertEqual(errors, [])
    for t in threads:
      self.assertFalse(t.is_alive())
    return traces

  def test_c_reentrancy_stack_walk(self):
    """Stack walker skips FRAME_OWNED_BY_CSTACK shims across C callbacks."""

    class _Sentinel:
      pass

    def leaf_work():
      total = 0
      for i in range(1000):
        total += i
      return total

    def re_repl(_):
      return str(leaf_work())

    def json_default(_):
      return re.sub(r'x+', re_repl, 'xxx')

    def sort_key(_):
      return json.dumps(_Sentinel(), default=json_default)

    def driver(stop):
      while not stop.is_set():
        sorted([3, 1, 2], key=sort_key)

    traces = self._profile_workers([driver])
    expected = ['leaf_work', 're_repl', 'json_default', 'sort_key', 'driver']
    self.assertTrue(
        any(_has_subsequence(tr, expected) for tr in traces),
        f'Expected C-reentrant chain {expected} in sampled traces',
    )

  def test_generator_and_contextmanager_stack_walk(self):
    """Generator, yield-from, and contextmanager frames walk in order."""

    @contextlib.contextmanager
    def cm_outer():
      yield

    def gen_leaf():
      total = 0
      for i in range(1000):
        total += i * i
      yield total

    def gen_mid():
      yield from gen_leaf()

    def gen_driver(stop):
      while not stop.is_set():
        with cm_outer():
          list(gen_mid())

    leaf_lines, leaf_start = inspect.getsourcelines(gen_leaf)
    leaf_end = leaf_start + len(leaf_lines) - 1
    traces = self._profile_workers([gen_driver])
    self.assertTrue(
        any(
            _has_subsequence(tr, ['gen_leaf', 'gen_mid', 'gen_driver'])
            for tr in traces
        )
    )
    for tr in traces:
      for name, _, lineno in tr:
        if name == 'gen_leaf' and lineno != -1:
          self.assertGreaterEqual(lineno, leaf_start)
          self.assertLessEqual(lineno, leaf_end)

  def test_deep_recursion_and_frame_objects(self):
    """Stacks > 128 truncate cleanly; materialized frames walk accurately."""

    def deep_worker(stop):
      while not stop.is_set():
        _deep_recurse(180)

    traces = self._profile_workers([deep_worker])
    self.assertTrue(traces)
    self.assertLessEqual(max(len(tr) for tr in traces), 128)
    self.assertTrue(
        any(len(tr) == 128 and tr[0][0] == '_deep_recurse' for tr in traces)
    )

    def inspected_leaf():
      _ = sys._getframe(0).f_back.f_code.co_name
      return sum(i * i for i in range(1500))

    def frame_worker(stop):
      while not stop.is_set():
        inspected_leaf()

    lines, start = inspect.getsourcelines(inspected_leaf)
    end = start + len(lines) - 1
    traces = self._profile_workers([frame_worker])
    self.assertTrue(
        any(
            _has_subsequence(tr, ['inspected_leaf', 'frame_worker'])
            for tr in traces
        )
    )
    for tr in traces:
      for name, _, lineno in tr:
        if name == 'inspected_leaf' and lineno != -1:
          self.assertGreaterEqual(lineno, start)
          self.assertLessEqual(lineno, end)

  def test_tracing_monitoring_and_code_reuse(self):
    """Profiling stays safe with settrace/monitoring and dynamic code churn."""

    def churn(stop):
      idx = 0
      while not stop.is_set():
        idx += 1
        body = '\n'.join(f'  x += {j}' for j in range(40))
        ns = {}
        exec(  # pylint: disable=exec-used
            compile(
                f'def big_{idx}():\n  x = 0\n{body}\n  return x\n',
                f'<big_{idx}>',
                'exec',
            ),
            ns,
        )
        ns[f'big_{idx}']()
        ns.clear()
        small_ns = {}
        exec(  # pylint: disable=exec-used
            compile(f'def sm_{idx}(): return 1\n', f'<sm_{idx}>', 'exec'),
            small_ns,
        )
        small_ns.clear()
        if idx % 50 == 0:
          gc.collect()

    def traced_churn(stop):
      def tracer(frame, event, arg):
        del frame, event, arg
        return tracer

      sys.settrace(tracer)
      try:
        churn(stop)
      finally:
        sys.settrace(None)

    self.assertTrue(self._profile_workers([traced_churn], duration_ns=400_000_000))

    if hasattr(sys, 'monitoring'):
      mon = sys.monitoring
      tool = mon.PROFILER_ID
      mon.use_tool_id(tool, 'cloud_profiler_stress_test')
      try:
        mon.register_callback(tool, mon.events.LINE, lambda c, l: None)
        mon.register_callback(tool, mon.events.PY_START, lambda c, o: None)
        mon.set_events(tool, mon.events.LINE | mon.events.PY_START)
        self.assertTrue(self._profile_workers([churn], duration_ns=400_000_000))
      finally:
        mon.set_events(tool, 0)
        mon.free_tool_id(tool)

  def test_mixed_real_world_churn(self):
    """Async generators, cancellation, gen.throw, exceptions, and thread churn."""

    async def agen():
      for i in range(4):
        await asyncio.sleep(0)
        yield i

    async def coro(idx):
      total = 0
      async for x in agen():
        total += x
        if idx % 5 == 0 and x == 1:
          await asyncio.sleep(10)
      return total

    async def async_driver(stop):
      while not stop.is_set():
        tasks = [asyncio.create_task(coro(i)) for i in range(25)]
        await asyncio.sleep(0)
        for i in range(0, len(tasks), 5):
          tasks[i].cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    class _Finalized:

      def __del__(self):
        _ = 1 + 1

    def exc_and_thread_worker(stop):
      idx = 0
      while not stop.is_set():
        idx += 1
        obj = _Finalized()
        ref = weakref.ref(obj, lambda _: None)
        del obj, ref
        try:
          raise ExceptionGroup('eg', [ValueError(idx)])
        except* ValueError:
          pass
        if idx % 200 == 0:
          threads = [
              threading.Thread(target=lambda: sum(range(200)))
              for _ in range(8)
          ]
          for t in threads:
            t.start()
          for t in threads:
            t.join()

    traces = self._profile_workers(
        [lambda stop: asyncio.run(async_driver(stop)), exc_and_thread_worker],
        duration_ns=600_000_000,
    )
    self.assertTrue(traces)

  @unittest.skipUnless(hasattr(os, 'fork'), 'os.fork required')
  def test_fork_child_profiling(self):
    """Verifies process_vm_readv uses the fresh child PID after os.fork()."""
    script = textwrap.dedent("""
        import os, threading
        from googlecloudprofiler import cpu_profiler
        assert cpu_profiler.unsupported_reason() is None
        pid = os.fork()
        if pid == 0:
          assert cpu_profiler.unsupported_reason() is None
          stop = threading.Event()
          def spin_child():
            x = 0
            while not stop.is_set():
              x += 1
          t = threading.Thread(target=spin_child)
          t.start()
          try:
            traces = cpu_profiler.CPUProfiler(period_ms=5)._profile(200_000_000)
          finally:
            stop.set()
            t.join(timeout=5)
          funcs = {frame[0] for tr in traces for frame in tr}
          assert 'spin_child' in funcs, funcs
          os._exit(0)
        _, status = os.waitpid(pid, 0)
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
        print('FORK_OK')
    """)
    result = subprocess.run(
        [sys.executable, '-X', 'faulthandler', '-c', script],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    self.assertEqual(
        result.returncode,
        0,
        f'rc={result.returncode}\nSTDOUT:{result.stdout}\nSTDERR:{result.stderr}',
    )
    self.assertIn('FORK_OK', result.stdout)


if __name__ == '__main__':
  unittest.main()
