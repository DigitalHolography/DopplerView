from __future__ import annotations

import h5py
import json
import numpy as np
import pytest

from dopplerview.pipeline.pipeline import Context, recording_status


def test_only_requested_results_count():
    steps = {"input": {"status": "succeeded"}, "a": {"status": "failed"},
             "b": {"status": "blocked"}, "c": {"status": "cached"}}
    assert recording_status(steps, ["a", "b"]) == "failed"
    assert recording_status(steps, ["a", "b", "c"]) == "partial"
    assert recording_status(steps, ["c"]) == "success"


class DopplerViewFolderDouble:
    measure_name = "measure"

    def __init__(self, h5_path):
        self.h5_path = h5_path

    def get_h5_path(self):
        return self.h5_path


def read_value(path):
    with h5py.File(path, "r") as h5:
        return h5["value"][()]


def test_partial_then_complete_same_path(bare_output_manager_factory, tmp_path):
    manager = bare_output_manager_factory()
    path = tmp_path / "measure_DV.h5"
    manager.set_DV_folder(DopplerViewFolderDouble(path))
    manager.cache_path = tmp_path / "cache.h5"
    with h5py.File(manager.cache_path, "w") as cache:
        for name in ("bad", "child", "good"):
            cache["metadata/step_hashes/" + name] = "old"

    ctx = Context.__new__(Context)
    ctx.output_manager = manager
    for status in ("success", "partial", "partial", "success"):
        manager.begin_run()
        steps = {"good": {"status": "cached"}}
        with h5py.File(manager.h5_path, "a") as out:
            out["good"] = 42
            if status == "partial":
                steps["bad"] = {"status": "failed", "error": "broken"}
                steps["child"] = {"status": "blocked", "blocked_by": ["bad"]}
            else:
                out["child"] = 7
                steps.update(bad={"status": "succeeded"}, child={"status": "succeeded"})
        ctx.run_report = {"status": status, "steps": steps}
        ctx.finish_output_manager(True)
        with h5py.File(path) as out:
            assert out.attrs["run_status"] == status
            assert json.loads(out["metadata/run_report"][()]) == ctx.run_report
            assert ("child" in out) == (status == "success")
            assert out["good"][()] == 42
    with h5py.File(manager.cache_path) as cache:
        assert list(cache["metadata/step_hashes"]) == ["good"]
    assert set(tmp_path.iterdir()) == {path, manager.cache_path}


def test_setting_folder_does_not_truncate_previous_result(
    bare_output_manager_factory, tmp_path
):
    final_path = tmp_path / "measure_DV.h5"
    with h5py.File(final_path, "w") as h5:
        h5.create_dataset("value", data=1)

    manager = bare_output_manager_factory()
    manager.set_DV_folder(DopplerViewFolderDouble(final_path))

    assert read_value(final_path) == 1


def test_failed_run_discards_temporary_h5_and_preserves_previous_result(
    bare_output_manager_factory, tmp_path
):
    final_path = tmp_path / "measure_DV.h5"
    with h5py.File(final_path, "w") as h5:
        h5.create_dataset("value", data=1)
    manager = bare_output_manager_factory()
    manager.set_DV_folder(DopplerViewFolderDouble(final_path))

    manager.begin_run()
    temporary_path = manager.temporary_h5_path
    with h5py.File(manager.h5_path, "a") as h5:
        h5.create_dataset("value", data=2)
    manager.abort_run()

    assert read_value(final_path) == 1
    assert not temporary_path.exists()


def test_successful_run_atomically_replaces_previous_result(
    bare_output_manager_factory, tmp_path
):
    final_path = tmp_path / "measure_DV.h5"
    with h5py.File(final_path, "w") as h5:
        h5.create_dataset("value", data=1)
    manager = bare_output_manager_factory()
    manager.set_DV_folder(DopplerViewFolderDouble(final_path))

    manager.begin_run()
    temporary_path = manager.temporary_h5_path
    with h5py.File(manager.h5_path, "a") as h5:
        h5.create_dataset("value", data=2)
    manager.commit_run()

    assert read_value(final_path) == 2
    assert not temporary_path.exists()
    assert manager.h5_path == final_path


def test_enqueued_output_is_an_immutable_snapshot(bare_output_manager_factory):
    manager = bare_output_manager_factory()
    manager.running = True
    original = np.array([1, 2, 3])

    class Context:
        def get(self, key):
            return original

        def has(self, key):
            return True

    manager.save_async("step", "artifact", Context())
    payload = manager.output_queue.get_nowait()
    original[0] = 99

    np.testing.assert_array_equal(payload.value, [1, 2, 3])
    assert payload.value.flags.writeable is False
    with pytest.raises(ValueError):
        payload.value[0] = 10


def test_async_writer_failure_aborts_publication_and_preserves_previous_result(
    bare_output_manager_factory, tmp_path
):
    final_path = tmp_path / "measure_DV.h5"
    with h5py.File(final_path, "w") as h5:
        h5.create_dataset("value", data=1)
    manager = bare_output_manager_factory()
    manager.schema = {"artifact": "value"}
    manager.output_enabled = False
    manager.set_DV_folder(DopplerViewFolderDouble(final_path))
    manager.begin_run()
    manager.start()

    class UnsupportedValue:
        pass

    class PayloadContext:
        def get(self, key):
            return UnsupportedValue()

        def has(self, key):
            return True

    manager.save_async("step", "artifact", PayloadContext())
    ctx = Context(output_manager=manager)

    with pytest.raises(RuntimeError, match="persistence failed"):
        ctx.finish_output_manager(success=True)

    assert read_value(final_path) == 1
    assert manager.temporary_h5_path is None
