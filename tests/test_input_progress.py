from dopplerview.ui.input_progress import InputProgress


def test_batch_records_keep_latest_preview_and_final_report():
    first = InputProgress("same.holo")
    second = InputProgress("same.holo")
    first.update("pipeline_start", (0, 2))
    first.update("preview_image", ("old",))
    first.update("preview_image", ("latest",))
    report = {"status": "partial", "steps": {
        "read": {"status": "cached"},
        "segment": {"status": "failed", "error": "missing model"},
        "export": {"status": "blocked", "blocked_by": ["segment"]},
        "optional": {"status": "not_executed"},
    }}
    first.update("pipeline_done", (0, 2, report))
    second.update("pipeline_start", (1, 2))
    second.update("pipeline_failed", (1, 2, "same.holo", "load error"))
    assert first.preview == "latest"
    assert first.steps == report["steps"]
    assert first.status == "partial"
    assert second.preview is None
    assert second.status == "failed"
    assert second.error == "load error"


def test_pause_retains_completed_results_and_preview():
    record = InputProgress("input.holo")
    record.update("pipeline_start", (0, 1))
    record.update("step_done", ("read", 1.0))
    record.update("preview_image", ("image",))
    record.update("step_start", ("process", 1, 2))
    record.update("paused", ())
    assert record.status == "paused"
    assert record.steps["process"]["status"] == "not_executed"
    record.update("pipeline_start", (0, 1))
    assert record.status == "running"
    assert record.steps["read"]["status"] == "succeeded"
    assert record.preview == "image"
