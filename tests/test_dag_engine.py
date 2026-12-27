from __future__ import annotations

import threading
import time

import pytest

from dopplerview.pipeline.dag import DAGEngine
from dopplerview.pipeline.step import BaseStep


def make_step(name, requires=(), produces=(), action=None, relevant_config=None):
    def run(self, ctx):
        if action is not None:
            action(ctx)
        for key in self.produces:
            if not ctx.has(key):
                ctx.set(key, f"{self.name}:{key}")

    def _relevant_config(self, ctx):
        if relevant_config is None:
            return ctx.dopplerview_config
        return relevant_config(ctx)

    return type(
        f"{name.title().replace('_', '')}Step",
        (BaseStep,),
        {
            "name": name,
            "requires": set(requires),
            "produces": set(produces),
            "run": run,
            "_relevant_config": _relevant_config,
        },
    )()


def test_builds_dependencies_and_resolves_minimal_target_subgraph():
    read = make_step("read", {"input"}, {"raw"})
    preprocess = make_step("preprocess", {"raw"}, {"image"})
    segment = make_step("segment", {"image"}, {"mask"})
    unrelated = make_step("unrelated", {"input"}, {"report"})

    engine = DAGEngine([read, preprocess, segment, unrelated])

    assert engine.execution_order.index("read") < engine.execution_order.index("preprocess")
    assert engine.execution_order.index("preprocess") < engine.execution_order.index("segment")
    assert engine._resolve_required_steps(["segment"]) == ["read", "preprocess", "segment"]


def test_rejects_duplicate_output_producers():
    first = make_step("first", produces={"shared"})
    second = make_step("second", produces={"shared"})

    with pytest.raises(ValueError, match="Multiple steps produce the same key"):
        DAGEngine([first, second])


def test_rejects_duplicate_step_names():
    first = make_step("duplicate", produces={"first"})
    second = make_step("duplicate", produces={"second"})

    with pytest.raises(ValueError, match="Duplicate step names"):
        DAGEngine([first, second])


def test_registration_order_breaks_dependency_ties_deterministically():
    first_root = make_step("first_root", {"input"}, {"first"})
    second_root = make_step("second_root", {"input"}, {"second"})
    second_child = make_step("second_child", {"second"}, {"second_result"})
    first_child = make_step("first_child", {"first"}, {"first_result"})

    engine = DAGEngine([first_root, second_root, second_child, first_child])

    assert engine.execution_order == [
        "first_root",
        "second_root",
        "second_child",
        "first_child",
    ]


def test_default_dag_concurrency_is_one():
    step = make_step("only", produces={"output"})

    assert DAGEngine([step]).max_workers == 1


def test_independent_steps_in_a_wave_overlap(fake_context_factory):
    barrier = threading.Barrier(2, timeout=2)
    intervals = {}
    interval_lock = threading.Lock()

    def action(name):
        def execute(_ctx):
            started = time.perf_counter()
            barrier.wait()
            time.sleep(0.02)
            finished = time.perf_counter()
            with interval_lock:
                intervals[name] = (started, finished)

        return execute

    left = make_step("left", {"input"}, {"left_value"}, action("left"))
    right = make_step("right", {"input"}, {"right_value"}, action("right"))
    engine = DAGEngine([left, right], max_workers=2)
    ctx = fake_context_factory({"input": "source"})

    engine.run(ctx)

    left_start, left_end = intervals["left"]
    right_start, right_end = intervals["right"]
    assert max(left_start, right_start) < min(left_end, right_end)


def test_parallel_wave_never_exceeds_dag_worker_bound(fake_context_factory):
    active = 0
    maximum_active = 0
    lock = threading.Lock()

    def action(_ctx):
        nonlocal active, maximum_active
        with lock:
            active += 1
            maximum_active = max(maximum_active, active)
        time.sleep(0.015)
        with lock:
            active -= 1

    steps = [
        make_step(f"branch_{index}", {"input"}, {f"value_{index}"}, action)
        for index in range(6)
    ]
    engine = DAGEngine(steps, max_workers=2)

    engine.run(fake_context_factory({"input": "source"}))

    assert maximum_active == 2


def test_failure_stops_dependent_execution(fake_context_factory):
    events = []

    def fail(_ctx):
        raise ValueError("deliberate failure")

    failing = make_step("failing", {"input"}, {"intermediate"}, fail)
    downstream = make_step("downstream", {"intermediate"}, {"result"})
    engine = DAGEngine([failing, downstream])
    ctx = fake_context_factory({"input": "source"})

    report = engine.run(ctx, callback=lambda event, *args: events.append((event, args)))
    assert report["failing"]["status"] == "failed"
    assert report["downstream"]["blocked_by"] == ["failing"]
    assert not ctx.has("result")
    assert ("step_failed", ("failing",)) in events


@pytest.mark.parametrize("workers", [1, 3])
def test_retry_same_recording(fake_context_factory, workers):
    ctx = fake_context_factory({"input": "source"})
    def unstable(ctx):
        ctx.set("a", "partial")
        if broken:
            raise ValueError("broken")
        ctx.set("a", "valid")

    engine = DAGEngine([
        make_step("bad", {"input"}, {"a"}, unstable),
        make_step("other", {"input"}, {"b"}),
        make_step("child", {"a"}, {"c"}),
        make_step("independent", {"b"}, {"d"}),
        make_step("join", {"c", "d"}, {"end"}),
    ], max_workers=workers)
    broken = False
    engine.run(ctx)
    broken = True
    ctx.values.pop("a")
    result = engine.run(ctx, ["join"])
    assert result["join"]["blocked_by"] == ["child"]
    assert result["independent"]["status"] in ("cached", "succeeded")
    assert all(not ctx.has(k) for k in ("a", "c", "end"))
    broken = False
    assert engine.run(ctx, ["join"])["join"]["status"] == "succeeded"
    assert ctx.get("a") == "valid"


def test_resume_reuses_completed_step_and_discards_interrupted_output(fake_context_factory):
    from dopplerview.utils.cancellation import CancellationToken, OperationCancelled

    ctx = fake_context_factory({"input": "source"})
    ctx.cancellation = CancellationToken()
    ctx.cancellation.stop_request = threading.Event()
    calls = []

    def interrupt_once(context):
        calls.append("process")
        if calls.count("process") == 1:
            context.set("result", "partial")
            context.cancellation.stop_request.set()

    engine = DAGEngine([
        make_step("read", {"input"}, {"raw"}, lambda ctx: calls.append("read")),
        make_step("process", {"raw"}, {"result"}, interrupt_once),
    ])
    with pytest.raises(OperationCancelled):
        engine.run(ctx)
    assert ctx.has("raw")
    assert not ctx.has("result")

    ctx.cancellation.stop_request.clear()
    report = engine.run(ctx)
    assert report["read"]["status"] == "cached"
    assert calls == ["read", "process", "process"]
    assert ctx.get("result") == "process:result"
