import logging
import sys
import traceback
from pathlib import Path

from dopplerview.input_output.output_manager import OutputManager
from dopplerview.pipeline.pipeline import Pipeline
from dopplerview.utils.cancellation import OperationCancelled

from dopplerview.ui.image_utils import build_step_preview

logger = logging.getLogger(__name__)


class _MultiprocessingQueueLogHandler(logging.Handler):
    """Forward log messages from the pipeline child process to the Tk parent process."""

    def __init__(self, queue_out):
        super().__init__()
        self.queue_out = queue_out

    def emit(self, record):
        try:
            self.queue_out.put((
                "log",
                {
                    "name": record.name,
                    "levelno": record.levelno,
                    "levelname": record.levelname,
                    "message": self.format(record),
                    "pathname": record.pathname,
                    "lineno": record.lineno,
                },
            ))
        except Exception:
            # Logging must never crash the worker.
            pass


class _QueueTextStream:
    """Redirect stdout/stderr lines from the child process to the parent logger."""

    def __init__(self, queue_out, *, levelno: int, name: str):
        self.queue_out = queue_out
        self.levelno = levelno
        self.name = name
        self._buffer = ""

    def write(self, text):
        if not text:
            return
        self._buffer += str(text)
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if line.strip():
                self.queue_out.put((
                    "log",
                    {
                        "name": self.name,
                        "levelno": self.levelno,
                        "levelname": logging.getLevelName(self.levelno),
                        "message": line,
                        "pathname": "",
                        "lineno": 0,
                    },
                ))

    def flush(self):
        if self._buffer.strip():
            self.queue_out.put((
                "log",
                {
                    "name": self.name,
                    "levelno": self.levelno,
                    "levelname": logging.getLevelName(self.levelno),
                    "message": self._buffer.strip(),
                    "pathname": "",
                    "lineno": 0,
                },
            ))
        self._buffer = ""


def _configure_child_process_logging(queue_out):
    """
    Configure logging in the spawned pipeline process.

    On Windows, multiprocessing uses spawn: the child process starts with a fresh
    interpreter and does not reliably inherit the parent logging handlers.  This
    handler forwards child logs to the parent process through the same event queue
    used for pipeline progress.
    """
    sys.stdout = _QueueTextStream(queue_out, levelno=logging.INFO, name="pipeline.stdout")
    sys.stderr = _QueueTextStream(queue_out, levelno=logging.ERROR, name="pipeline.stderr")

    # huggingface_hub installs a console handler while this windowed worker's
    # stderr is still None. Let its records propagate through our queue handler
    # instead of producing logging-framework tracebacks.
    huggingface_logger = logging.getLogger("huggingface_hub")
    huggingface_logger.handlers.clear()
    huggingface_logger.propagate = True

    # Internal logging failures should never be presented as pipeline failures.
    logging.raiseExceptions = False

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(logging.DEBUG)

    handler = _MultiprocessingQueueLogHandler(queue_out)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root_logger.addHandler(handler)

def pipeline_process_worker(command_queue, queue_out, stop_request=None):
    """
    Run GUI pipeline commands in a persistent child process.

    The Tk process must remain UI-only.  This isolates native crashes/hangs from
    OpenCV, ONNXRuntime, PyTorch, h5py, etc. from Tkinter's event loop. Keeping
    this process alive between runs also keeps the Pipeline context and its
    runtime cache alive.
    """
    _configure_child_process_logging(queue_out)

    pipeline = None

    while True:
        run_spec = command_queue.get()
        if run_spec is None:
            if pipeline is not None:
                pipeline.close()
            return

        try:
            h5_schema_path = run_spec["h5_schema_path"]
            output_config_path = run_spec["output_config_path"]
            models_config_path = run_spec["models_config_path"]
            dopplerview_config_path = run_spec.get("dopplerview_config_path")
            input_list = [Path(p) for p in run_spec["input_list"]]
            targets = run_spec.get("steps")
            selected_models = run_spec.get("selected_models", {})
            config_mode = run_spec.get("config_mode", "default")
            output_enabled = bool(run_spec.get("output_enabled", False))
            execution_profile = run_spec.get("execution_profile")
            execution_settings = run_spec.get("execution_settings", {})

            if pipeline is None:
                output_manager = OutputManager(
                    h5_schema_path,
                    output_config_path,
                    output_enabled=output_enabled,
                )
                pipeline = Pipeline(
                    output_manager=output_manager,
                    execution_profile=execution_profile,
                )
            elif output_enabled:
                pipeline.ctx.output_manager.enable_output()
            else:
                pipeline.ctx.output_manager.disable_output()

            pipeline.ctx.cancellation.stop_request = stop_request
            pipeline.set_execution_profile(execution_profile)

            pipeline.load_model_registry(models_config_path)
            if dopplerview_config_path and Path(dopplerview_config_path).exists():
                pipeline.load_dopplerview_config(dopplerview_config_path)
            pipeline.set_execution_overrides(execution_settings)

            try:
                pipeline.set_config_mode(config_mode)
            except Exception:
                logger.exception("Failed to set pipeline config mode in worker")

            for task_name, model_name in selected_models.items():
                if model_name:
                    try:
                        pipeline.ctx.change_model_for_task(task_name, model_name)
                    except Exception:
                        logger.exception("Failed to select model %s for task %s", model_name, task_name)

            # Updating the batch list must not clear the current measure's
            # runtime cache. load_input_folder() will clear it itself when the
            # next run actually switches to another measure.
            pipeline.ctx.clear_input_list()
            pipeline.load_input_list_from_list(input_list)

            input_index = None

            def callback(event, *args):
                nonlocal input_index
                if event in ("batch_start", "batch_done"):
                    queue_out.put((event, args))
                    return
                if event == "pipeline_start":
                    input_index = args[0]
                if event == "pipeline_done":
                    args = (*args, pipeline.ctx.run_report)
                queue_out.put(("input_event", (input_index, event, args)))

                if event == "step_done" and args:
                    step_name = args[0]
                    try:
                        preview = build_step_preview(pipeline)
                    except Exception:
                        logging.exception("Preview failed for %s", step_name)
                        return
                    if preview is not None:
                        queue_out.put(("input_event", (input_index, "preview_image", (preview,))))

            def wait_for_resume():
                queue_out.put(("input_event", (input_index, "paused", ())))
                command = command_queue.get()
                if command is None:
                    pipeline.close()
                    return False
                return command == "resume"

            pipeline.run_batch(targets=targets, callback=callback, wait_for_resume=wait_for_resume)
            queue_out.put(("worker_done", None))

        except OperationCancelled:
            return
        except BaseException:
            queue_out.put(("error", traceback.format_exc()))
