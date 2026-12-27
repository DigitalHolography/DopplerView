"""In-memory results for one entry in the current GUI batch."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class InputProgress:
    path: str
    status: str = "pending"
    preview: Any = None
    steps: dict = field(default_factory=dict)
    error: str | None = None

    def interrupt(self, status):
        self.status = status
        for name, result in self.steps.items():
            if result["status"] == "running":
                self.steps[name] = {"status": "not_executed"}

    def update(self, event, data):
        if event == "pipeline_start":
            self.status = "running"
        elif event == "preview_image":
            self.preview = data[0]
        elif event == "paused":
            self.interrupt("paused")
        elif event == "pipeline_failed":
            self.interrupt("failed")
            self.error = data[3]
        elif event == "pipeline_done":
            report = data[2]
            self.status = report["status"]
            self.steps.update(report["steps"])
        elif event == "step_done":
            self.steps[data[0]] = {"status": "succeeded", "elapsed": data[1]}
        elif event in ("step_start", "step_running"):
            self.steps[data[0]] = {"status": "running"}
        elif event == "step_skipped":
            self.steps[data[0]] = {"status": "cached"}
        elif event in ("step_failed", "step_blocked"):
            self.steps[data[0]] = {"status": event.removeprefix("step_")}
