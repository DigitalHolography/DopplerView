from pathlib import Path
import hashlib
import h5py
from copy import deepcopy
import os
import threading
import traceback
import time
from dopplerview.input_output import user_config, read_folder, h5_file
from dopplerview.models.registry import ModelRegistryConfig
import json
from typing import Any, Dict

from dopplerview.pipeline.dag import DAGEngine
from dopplerview.pipeline.definition import PipelineDefinition
from dopplerview.pipeline.execution_profile import ExecutionProfile
from dopplerview.pipeline.execution_policy import ExecutionPolicy
from dopplerview.models.manager import ModelManager
from dopplerview.input_output.output_manager import OutputManager
from dopplerview.utils import json_utils
from dopplerview.utils.native_threads import configure_native_threads
from dopplerview.utils.shared_executor import SharedExecutor
from dopplerview.utils.cancellation import CancellationToken
from dopplerview.utils.runtime_metrics import (
    RuntimeMetrics,
    process_snapshot,
    record_for_context,
)

from dopplerview.input_output.read_folder import DopplerViewFolder, HolodopplerFolder

import logging
logger = logging.getLogger(__name__)
class Context:
    """
    Execution context shared across all steps.

    Holds:
        - runtime data (intermediate results)
        - configuration
        - services (models, output, etc.)
    """

    def __init__(self, output_manager, debug_mode=False, execution_profile=None):
        self.model_registry_path = None
        self.model_manager = None
        self.model_instances = {}
        self.metadata = {
            "step_hashes": {},
            "artifact_fingerprints": {},
        }
        self.runtime_metrics = RuntimeMetrics()
        self.input_list = []

        self.measure_folder = None  # The measure folder containing the HD folder and the DV folder, set when loading input
        self.HD_folder = None       # The Holodoppler folder containing the raw input data, set when loading input
        self.DV_folder = None       # The DopplerView folder containing the output and cache, set when running the pipeline
        self.output_manager = output_manager
        self.debug_mode = debug_mode
        self.execution_profile = ExecutionProfile.resolve(execution_profile)
        self.execution_policy = ExecutionPolicy.from_config(
            profile=self.execution_profile
        )
        self.cancellation = CancellationToken()
        self.parallel = SharedExecutor(
            self.execution_policy.cpu_workers,
            self.execution_policy.available_cpus,
            cancellation=self.cancellation,
        )
        configure_native_threads(self.execution_policy.native_threads_per_task)
        self.dopplerview_config = None
        self._base_dopplerview_config = None
        self.execution_overrides = {}
        self.dopplerview_config_path = None
        self.DV_config_mode = "local"
        self.holodoppler_config = None

        # Runtime data storage
        self.__cache: Dict[str, Any] = {}

        self.lock = threading.RLock()
        self.cache_lock = threading.Lock()
        self.model_lock = threading.Lock()

    def _init_cache(self, initial_data: Dict[str, Any] = None):
        with self.lock:
            for key, value in (initial_data or {}).items():
                self.__cache[key] = (value, 'cached')

    def load_default_manager(self):
        models_config = user_config.ensure_config_file("models.yaml")
        logger.info(f"[Pipeline] Loading model registry from {models_config}")
        registry = ModelRegistryConfig(models_config)
        self.model_manager = ModelManager(registry, cache_dir="~/.cache/dopplerview/models")

    def load_manager(self, config_path):
        logger.info(f"[Pipeline] Loading model registry from {config_path}")
        self.model_registry_path = config_path
        registry = ModelRegistryConfig(config_path)
        self.model_manager = ModelManager(registry, cache_dir="~/.cache/dopplerview/models")

    def ensure_config(self):
        if self.model_manager is None:
            self.load_default_manager()

    def load_config(self, config_path):
        config = json.load(open(config_path))
        return json_utils.remove_spaces_from_keys(config)
    
    def set_config_mode(self, mode):
        if mode not in ["local", "default"]:
            raise ValueError(f"Invalid config mode: {mode}. Supported modes are 'local' and 'default'.")
        self.DV_config_mode = mode
    
    def load_dopplerview_config(self, config_path):
        self.dopplerview_config_path = config_path
        self._base_dopplerview_config = self.load_config(config_path)
        self._apply_execution_overrides()
        self.configure_execution_policy()
        logger.info(f"[Pipeline] Using DopplerView config file: {config_path}")

    def set_execution_overrides(self, settings=None):
        allowed = {"NumberOfWorkers", "DagConcurrency"}
        settings = dict(settings or {})
        unknown = set(settings) - allowed
        if unknown:
            raise ValueError(
                "Unknown execution setting(s): " + ", ".join(sorted(unknown))
            )
        self.execution_overrides = settings
        if self._base_dopplerview_config is not None:
            self._apply_execution_overrides()
            self.configure_execution_policy()

    def _apply_execution_overrides(self):
        self.dopplerview_config = deepcopy(self._base_dopplerview_config)
        if self.execution_overrides:
            execution = self.dopplerview_config.setdefault("Execution", {})
            execution.update(self.execution_overrides)
    
    def load_holodoppler_config(self, config_path, *, input_file=None):
        # Keep the sampling rate and stride together. A sidecar may be stale.
        required = {"sampling_freq", "batch_stride"}
        if input_file is not None:
            with h5py.File(input_file, "r") as handle:
                embedded = json_utils.remove_spaces_from_keys(h5_file.read_hd_parameters(handle))
            if required.issubset(embedded):
                self.holodoppler_config = embedded
                logger.info("[Pipeline] Using embedded HD_parameters from %s", input_file)
                return
        if config_path is None:
            raise FileNotFoundError(f"No HD timing parameters or recognized sidecar for {input_file}")
        sidecar = self.load_config(config_path)
        if not isinstance(sidecar, dict) or not required.issubset(sidecar):
            raise ValueError(f"Missing sampling_freq or batch_stride in {config_path}")
        self.holodoppler_config = sidecar
        logger.info("[Pipeline] Using Holodoppler config file: %s", config_path)

    def _read_h5_into_cache(self):
        if self.DV_folder is None:
            raise RuntimeError("DopplerView folder not initialized. Cannot read from H5 cache.")
        h5_cache_path = self.output_manager.cache_path

        if not h5_cache_path.exists():
            logger.info(f"[Pipeline] No cache file found at {h5_cache_path}. Skipping cache loading.")
            return
        
        logger.info(f"[Pipeline] Reading cache from {h5_cache_path}")

        cache, metadata = h5_file.read_h5_to_dict(h5_cache_path)
        self._init_cache(cache)
        self.metadata.update(metadata)

    def ensure_directory(self, path):
        path = Path(path)
        if not os.path.isdir(path):
            extension = path.suffix
            if extension == ".holo":
                self.measure_name = path.stem
                return path.parent / self.measure_name
            raise NotADirectoryError(f"Expected a directory or .holo file, but got: {path}")
        return path

    def load_input_folder(self, folder_path):
        measure_folder = self.ensure_directory(folder_path)
        if measure_folder == self.measure_folder and self.holodoppler_config is not None:
            logger.info(f"[Pipeline] Input folder already loaded: {measure_folder}")
            return
        self.clear()  # Clear cache before loading new input
        self.holodoppler_config = None  # A failed load must not reuse the previous timing.
        self.measure_folder = measure_folder

        self.output_manager.unset_DV_folder()  # Unset previous DV folder to avoid accidentally writing outputs to the wrong place if the new input doesn't have a DV folder
        self.load_DV_folder()
        self.output_manager.set_DV_folder(self.DV_folder)

        if self.debug_mode:
            self._read_h5_into_cache()

        self.HD_folder = HolodopplerFolder(self.measure_folder)
        logger.info(f"[Pipeline] Loading Holodoppler folder: {self.HD_folder.directory}")
        self.set("input_file", self.HD_folder.input_file)
        self.load_holodoppler_config(
            self.HD_folder.holodoppler_config, input_file=self.HD_folder.input_file
        )

    def load_DV_folder(self):
        if not self.measure_folder:
            raise RuntimeError("Measure folder not set. Cannot load DopplerView folder.")
        self.DV_folder = DopplerViewFolder(self.measure_folder)
        
        if self.DV_config_mode == "local":
            # Load configs from folder
            self.load_dopplerview_config(self.DV_folder.dopplerview_config)

    def extend_input_list(self, input_list):
        with self.lock:
            self.input_list.extend(input_list)

    def load_input_list_from_file(self, input_list):
        """ 
        Loads a list of input folders for batch processing. 
        The list can be provided as a text file (one folder path per line) or as a directory containing subdirectories for each input folder.
        """
        if not os.path.exists(input_list):
            raise FileNotFoundError(f"Folder list file not found: {input_list}")
        
        with open(input_list, "r") as f:
            for line in f:
                line = line.strip()
                if os.path.isdir(line) or (line.endswith(".holo") and os.path.isfile(line)):
                    self.input_list.append(line)
    
    def change_model_for_task(self, task_name: str, model_name: str):
        self.model_manager.change_task_model(task_name, model_name)

    def get_model(self, model_name):
        with self.model_lock:
            if model_name not in self.model_instances:
                spec, path = self.model_manager.resolve(model_name)
                model = ModelManager.build_model_wrapper(
                    spec,
                    path,
                    execution_policy=self.execution_policy,
                )
                self.model_instances[model_name] = model

        return self.model_instances[model_name]
    
    def get_current_model_name_for_task(self, task_name):
        return self.model_manager.get_current_model_name_for_task(task_name)
    
    def get_current_model_for_task(self, task_name):
        model_name = self.model_manager.get_current_model_name_for_task(task_name)
        return self.get_model(model_name)

    def get_model_identity(self, model_name):
        """Return registry identity without downloading or loading the model."""
        return self.model_manager.get_identity(model_name)

    def get_artifact_fingerprint(self, key):
        with self.lock:
            return self.metadata.setdefault("artifact_fingerprints", {}).get(key)

    def set_artifact_fingerprints(self, step_name, keys, step_fingerprint):
        with self.lock:
            identities = self.metadata.setdefault("artifact_fingerprints", {})
            for key in keys:
                payload = f"{step_name}:{key}:{step_fingerprint}"
                identities[key] = hashlib.sha256(payload.encode()).hexdigest()

    def record_step_fingerprint(self, step_name, keys, step_fingerprint):
        """Atomically publish step and produced-artifact identities."""
        with self.lock:
            self.metadata.setdefault("step_hashes", {})[
                step_name
            ] = step_fingerprint
            self.set_artifact_fingerprints(
                step_name,
                keys,
                step_fingerprint,
            )
    
    def create_output_folder(self):
        if self.DV_folder is None:
            self.load_DV_folder()

        self.output_manager.set_DV_folder(self.DV_folder)
        self.output_manager.begin_run()
        self.output_manager.set_dopplerview_config(self.dopplerview_config)
        self.output_manager.ensure_output_folder()  # Lazily create the output folder when we actually need to output something, to avoid creating empty output folders for runs that don't produce any outputs
        self.output_manager.write_app_versions(self.HD_folder.input_file)
    
    def start_output_manager(self):
        self.output_manager.start()

    def stop_output_manager(self):
        self.output_manager.close_workers()

    def finish_output_manager(self, success):
        try:
            self.output_manager.close_workers()
        except Exception:
            self.output_manager.abort_run()
            raise
        if success:
            try:
                report = getattr(self, "run_report", None)
                if report:
                    self.output_manager.write_run_report(report)
                self.output_manager.commit_run()
            except Exception:
                self.output_manager.abort_run()
                raise
        else:
            self.output_manager.abort_run()

    def set(self, key: str, value: Any):
        with self.lock:
            self.__cache[key] = (value, 'produced')
            self.metadata.setdefault("artifact_fingerprints", {}).pop(key, None)

    def get(self, key: str):
        with self.lock:
            return self.__cache.get(key)[0] if key in self.__cache else None

    def has(self, key: str) -> bool:
        with self.lock:
            return key in self.__cache

    def require(self, key: str):
        with self.lock:
            if key not in self.__cache:
                raise RuntimeError(f"Missing required context key: '{key}'")
            return self.get(key)
        
    def discard_step(self, name, keys):
        with self.lock:
            self.metadata["step_hashes"].pop(name, None)
            for key in keys:
                self.__cache.pop(key, None)
                self.metadata["artifact_fingerprints"].pop(key, None)

    def clear_input_list(self):
        with self.lock:
            self.input_list = []

    def clear(self):
        with self.lock:
            self.__cache.clear()
            self.metadata["artifact_fingerprints"] = {}

    def is_empty(self):
        return self.__cache == {}
    
    def cache_value(self, key):
        with self.lock:
            self.__cache[key] = (self.__cache[key][0], 'cached')
    
    def cache_values(self, keys):
        for key in keys:
            if key in self.__cache and self.__cache[key][1] != 'cached':
                self.cache_value(key)

    def get_produced_values(self):
        with self.lock:
            return dict([(key, value) for key, (value, status) in self.__cache.items() if status == 'produced'])

    def get_number_of_workers(self, default=0.5):
        """Compatibility accessor for code not yet using ``ctx.parallel``."""
        return self.execution_policy.cpu_workers

    def configure_execution_policy(self):
        policy = ExecutionPolicy.from_config(
            self.dopplerview_config,
            profile=self.execution_profile,
        )
        if policy == self.execution_policy:
            return policy
        old_executor = self.parallel
        native_policy_changed = (
            policy.native_threads_per_task
            != self.execution_policy.native_threads_per_task
        )
        self.execution_policy = policy
        self.parallel = SharedExecutor(
            policy.cpu_workers,
            policy.available_cpus,
            cancellation=self.cancellation,
        )
        configure_native_threads(policy.native_threads_per_task)
        old_executor.shutdown()
        if native_policy_changed:
            self.model_instances.clear()
        return policy

    def close(self):
        self.parallel.shutdown()
    
    # def export_cache(self, filepath):
    #     cache = {}
    #     with self.cache_lock:
    #         for key, (value, status) in self.__cache.items():
    #             if status == 'produced':  # Only export values that were produced and not yet cached
    #                 cache[key] = value
    #                 self.cache_value(key)  # Mark as cached after exporting
    #     h5_file.write_dict_to_h5(cache, filepath, overwrite=False)

def recording_status(steps, targets):
    completed = sum(steps[name]["status"] in ("succeeded", "cached") for name in targets)
    if completed == len(targets):
        return "success"
    return "partial" if completed else "failed"


class Pipeline:
    def __init__(
        self,
        output_manager,
        debug_mode=False,
        execution_profile=None,
        definition=None,
    ):
        """
        Initializes the pipeline with the given model registry and configuration.
        Args:
            model_registry: Configuration for available models.
            h5_schema: Schema defining how to store outputs in HDF5.
            dopplerview_config: DopplerView configuration dictionary (optional). If None, the dopplerview configuration found in the dopplerview folder will be used.
            debug_mode: If True, steps outputs are read from the .h5, and only targeted steps are re-run. This is useful for debugging specific steps without having to re-run the entire pipeline.
        """
        self.ctx = Context(
            output_manager=output_manager,
            debug_mode=debug_mode,
            execution_profile=execution_profile,
        )

        self.definition = definition or PipelineDefinition.default()
        self.steps = list(self.definition.steps)

        self.engine = DAGEngine(
            self.definition,
            debug_mode=debug_mode,
            max_workers=self.ctx.execution_policy.dag_concurrency,
        )

    @property
    def execution_profile(self):
        return self.ctx.execution_profile

    def set_execution_profile(self, profile):
        resolved = ExecutionProfile.resolve(profile)
        self.ctx.execution_profile = resolved
        policy = self.ctx.configure_execution_policy()
        self.engine.max_workers = policy.dag_concurrency

    def get_step_names(self):
        return self.definition.execution_order
    
    def is_cached(self, step_name):
        if self.ctx.is_empty():
            return False  # Cache not loaded, treat as not cached
        step = self.engine.steps[step_name]
        return self.engine._should_run(step, self.ctx) == False
    
    def resolve_execution_graph(self, targets=None):
        return self.definition.resolve_execution_graph(targets)
    
    def get_downstream_steps(self, step_name):
        return self.definition.get_downstream_steps(step_name)

    def load_dopplerview_config(self, config_path):
        self.ctx.load_dopplerview_config(config_path)

    def load_input(self, input_path):
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input path not found: {input_path}")
        if os.path.isdir(input_path):
            self.load_batch_folder(input_path)
        elif input_path.suffix == ".txt":
            self.ctx.load_input_list_from_file(input_path)
        elif os.path.isfile(input_path) and input_path.suffix == ".holo":
            self.ctx.extend_input_list([input_path])

    def load_input_list_from_file(self, folder_list_path):
        self.ctx.load_input_list_from_file(folder_list_path)

    def load_input_list_from_list(self, input_list):
        for input in input_list:
            self.load_input(input)

    def load_batch_folder(self, folder_path):
        holo_files = read_folder.search_holo_files(folder_path)
        logger.info(f"[Pipeline] Found {len(holo_files)} .holo files in {folder_path} for batch processing: {holo_files}")
        if len(holo_files) == 0:
            raise FileNotFoundError(f"No .holo file found in {folder_path}")
        self.ctx.extend_input_list(holo_files)

    def load_model_registry(self, config_path):
        self.ctx.load_manager(config_path)
    
    def load_h5_schema(self, config_path):
        self.ctx.load_h5_schema(config_path)

    def load_output_config(self, config_path):
        self.ctx.load_output_config(config_path)

    def set_targets(self, targets):
        self.engine.set_targets(targets)

    def set_config_mode(self, mode):
        self.ctx.set_config_mode(mode)

    def set_execution_overrides(self, settings=None):
        self.ctx.set_execution_overrides(settings)

    def run(self, targets=None, callback=None):
        if not self.ctx.has("input_file"):
            raise RuntimeError("Input path not set. Please load input folder before running the pipeline.")
        if self.ctx.dopplerview_config is None:
            raise RuntimeError("Configuration not loaded. Please load a configuration file before running the pipeline.")
        
        self.ctx.ensure_config()
        self.ctx.cancellation.reset()
        policy = self.ctx.configure_execution_policy()
        self.engine.max_workers = policy.dag_concurrency

        logger.info(
            "[Pipeline] Execution policy: %s",
            policy.describe(),
        )

        self.ctx.create_output_folder()
        self.ctx.start_output_manager()

        start_time = time.perf_counter()
        run_start = process_snapshot()
        status = "failed"
        execution_error = None
        try:
            self.ctx.run_report = None
            steps = self.engine.run(self.ctx, targets, callback=callback)
            requested = self.engine.targets
            # Include unselected steps so consumers can distinguish them from blockers.
            for name in self.engine.execution_order:
                steps.setdefault(name, {"status": "not_executed"})
            status = recording_status(steps, requested)
            self.ctx.run_report = {"status": status, "targets": requested, "steps": steps}
        except BaseException as error:
            execution_error = error
            raise
        finally:
            try:
                elapsed = time.perf_counter() - start_time
                run_end = process_snapshot()
                record_for_context(
                    self.ctx,
                    "pipeline",
                    status=status,
                    duration_s=elapsed,
                    process_rss_start_mb=run_start["rss_mb"],
                    process_rss_end_mb=run_end["rss_mb"],
                    process_rss_delta_mb=run_end["rss_mb"] - run_start["rss_mb"],
                    process_threads_start=run_start["process_threads"],
                    process_threads_end=run_end["process_threads"],
                )
            finally:
                try:
                    self.ctx.finish_output_manager(success=status in ("success", "partial"))
                except Exception:
                    if execution_error is None:
                        raise
                    logger.exception(
                        "[Pipeline] Output cleanup also failed; preserving the "
                        "original execution error"
                    )
        logger.info(f"[Pipeline] Finished execution in {elapsed:.2f}s\n")

        # # If in debug mode, save the entire cache to the H5 file after execution
        # if self.ctx.debug_mode:
        #     logger.info(f"[Pipeline] Saving cache to H5 file.")
        #     self.ctx.output_manager.save_cache(self.ctx)
        return self.ctx

    def run_batch(self, targets=None, callback=None):
        batch_started = time.perf_counter()
        if callback:
            callback("batch_start", len(self.ctx.input_list))

        results = []
        total = len(self.ctx.input_list)

        for i, input_path in enumerate(self.ctx.input_list):
            logger.info("[Run Batch] Processing file: %s", input_path)

            if callback:
                callback("pipeline_start", i, total)

            try:
                self.ctx.load_input_folder(input_path)
                self.run(targets=targets, callback=callback)

            except Exception:
                error_text = traceback.format_exc()

                logger.error(
                    "[Run Batch] Failed processing file %s:\n%s",
                    input_path,
                    error_text,
                )

                results.append({
                    "input": str(input_path),
                    "status": "failed",
                    "error": error_text,
                })

                if callback:
                    callback("pipeline_failed", i, total, str(input_path), error_text)

                continue

            report = getattr(self.ctx, "run_report", None) or {"status": "success", "steps": {}}
            errors = [f"{name}: {step['error']}" for name, step in report["steps"].items()
                      if step["status"] == "failed"]
            results.append({"input": str(input_path), **report, "error": "\n".join(errors) or None})

            if callback:
                callback("pipeline_done", i, total)

        if callback:
            callback("batch_done", results)

        succeeded = sum(result["status"] == "success" for result in results)
        failed = sum(result["status"] == "failed" for result in results)
        metrics = getattr(self.ctx, "runtime_metrics", None)
        if metrics is not None:
            metrics.record(
                "batch",
                duration_s=time.perf_counter() - batch_started,
                inputs=total,
                succeeded=succeeded,
                partial=len(results) - succeeded - failed,
                failed=failed,
            )

        return results

    def close(self):
        self.ctx.close()

