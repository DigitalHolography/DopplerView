# dopplerview/core/dag.py

from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Dict, Iterable, List, Optional, Set, Union
from dopplerview.utils.cancellation import OperationCancelled
import threading
import time
import logging

from dopplerview.pipeline.step import BaseStep
from dopplerview.pipeline.definition import PipelineDefinition
from dopplerview.utils.runtime_metrics import (
    ProcessMemoryMeasurement,
    available_cpu_count,
    record_for_context,
)

logger = logging.getLogger(__name__)


class DAGEngine:
    """
    Directed Acyclic Graph execution engine.

    - Resolves dependencies automatically
    - Executes independent steps in parallel (wave-based scheduling)
    - Executes only required steps, with cache validation
    """

    def __init__(
        self,
        steps: Union[Iterable[BaseStep], PipelineDefinition],
        debug_mode: bool = False,
        max_workers: Optional[int] = 1,
    ):
        self.definition = (
            steps if isinstance(steps, PipelineDefinition) else PipelineDefinition(steps)
        )
        registered_steps = list(self.definition.steps)
        self.steps: Dict[str, BaseStep] = dict(self.definition.steps_by_name)
        self._registration_index = {
            step.name: index for index, step in enumerate(registered_steps)
        }
        self.debug_mode = debug_mode
        self.max_workers = max_workers

        self.graph = self.definition.graph
        self.reverse_graph = self.definition.reverse_graph
        self.execution_order = self.definition.execution_order

        # Mutable state reset between run() calls
        self._invalidated: Set[str] = set()
        self._steps_to_run: Optional[List[str]] = None
        self._lock = threading.Lock()  # Guards shared mutable state during parallel runs

    # ------------------------------------------------------------------
    # Graph construction
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_unique_names(steps: List[BaseStep]) -> None:
        if not steps:
            raise ValueError("No steps registered in DAG.")
        names = [step.name for step in steps]
        seen = set()
        duplicates = []
        for name in names:
            if name in seen and name not in duplicates:
                duplicates.append(name)
            seen.add(name)
        if duplicates:
            raise ValueError(
                "Duplicate step names detected: " + ", ".join(duplicates)
            )

    def _ordered(self, names: Iterable[str]) -> List[str]:
        """Use registration order as the deterministic graph tie-breaker."""
        return sorted(names, key=self._registration_index.__getitem__)

    def _build_dependency_graph(self) -> Dict[str, Set[str]]:
        """
        Build a producer → consumer graph based on produced/required keys.
        graph[A] = {B, C}  means A must finish before B and C can start.
        """
        key_producers: Dict[str, str] = {}
        graph: Dict[str, Set[str]] = defaultdict(set)

        for step in self.steps.values():
            for key in step.produces:
                if key in key_producers:
                    raise ValueError(f"Multiple steps produce the same key: '{key}'")
                key_producers[key] = step.name

        for step in self.steps.values():
            for required_key in step.requires:
                producer = key_producers.get(required_key)
                if producer:
                    graph[producer].add(step.name)

        # Ensure every step appears in the graph (even if it has no edges)
        for name in self.steps:
            graph.setdefault(name, set())

        return dict(graph)

    def _build_reverse_graph(self) -> Dict[str, Set[str]]:
        """consumer → set of producers (used for ancestor traversal)."""
        reverse: Dict[str, Set[str]] = defaultdict(set)
        for producer, consumers in self.graph.items():
            for consumer in consumers:
                reverse[consumer].add(producer)
        return dict(reverse)

    # ------------------------------------------------------------------
    # Topological sort (Kahn's algorithm)
    # ------------------------------------------------------------------

    def _topological_sort(self) -> List[str]:
        in_degree = {name: 0 for name in self.steps}
        for consumers in self.graph.values():
            for node in consumers:
                in_degree[node] += 1

        queue = deque(
            self._ordered(name for name, degree in in_degree.items() if degree == 0)
        )
        order: List[str] = []

        while queue:
            node = queue.popleft()
            order.append(node)
            newly_ready = []
            for neighbor in self._ordered(self.graph[node]):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    newly_ready.append(neighbor)
            queue.extend(newly_ready)
            queue = deque(self._ordered(queue))

        if len(order) != len(self.steps):
            raise RuntimeError("Cycle detected in pipeline DAG.")

        return order

    # ------------------------------------------------------------------
    # Wave decomposition (parallelism)
    # ------------------------------------------------------------------

    def build_execution_waves(self, steps_to_run: List[str]) -> List[List[str]]:
        """
        Partition *steps_to_run* into sequential waves.
        All steps within a wave are independent and can run in parallel.

        A step enters wave N when all its required producers (that are
        included in steps_to_run) have been assigned to waves 0..N-1.
        """
        run_set = set(steps_to_run)
        wave_index: Dict[str, int] = {}

        for name in steps_to_run:  # already in topological order
            producers_in_run = self.reverse_graph.get(name, set()) & run_set
            if producers_in_run:
                wave_index[name] = max(wave_index[p] for p in producers_in_run) + 1
            else:
                wave_index[name] = 0

        max_wave = max(wave_index.values(), default=0)
        waves: List[List[str]] = [[] for _ in range(max_wave + 1)]
        for name, idx in wave_index.items():
            waves[idx].append(name)

        return waves

    # ------------------------------------------------------------------
    # Cache / invalidation helpers
    # ------------------------------------------------------------------

    def _collect_downstream(self, step_name: str) -> Set[str]:
        visited: Set[str] = set()

        def dfs(node: str) -> None:
            for child in self._ordered(self.graph.get(node, set())):
                if child not in visited:
                    visited.add(child)
                    dfs(child)

        dfs(step_name)
        return visited

    def _should_run(self, step: BaseStep, ctx) -> bool:
        """
        Determine whether a step needs to execute.

        Runs when:
        1. Explicitly invalidated (upstream changed).
        2. Any output key is absent from the cache.
        3. Fingerprint changed (skipped in debug_mode when outputs present).
        """
        with self._lock:
            already_invalidated = step.name in self._invalidated

        if already_invalidated:
            return True

        missing_output = not all(ctx.has(k) for k in step.produces)
        if missing_output:
            if self.debug_mode:
                for k in step.produces:
                    if not ctx.has(k):
                        logger.info(
                            f"    - Missing output '{k}' for step '{step.name}'."
                            " Marking for execution."
                        )
            self._mark_invalidated(step.name)
            return True

        if ctx.metadata.get("step_hashes", {}).get(step.name) is None:
            if self.debug_mode:
                logger.info(
                    f"    - No previous hash for step '{step.name}'. "
                    "Marking for execution."
                )
            self._mark_invalidated(step.name)
            return True
        
        new_hash = step.fingerprint(ctx)
        old_hash = ctx.metadata["step_hashes"].get(step.name)
        if old_hash != new_hash:
            if self.debug_mode:
                logger.info(
                    f"    - Hash mismatch for step '{step.name}'. "
                    "Marking for execution."
                )
            self._mark_invalidated(step.name)
            return True

        return False

    def _mark_invalidated(self, step_name: str) -> None:
        """Thread-safe invalidation of a step and all its downstream dependents."""
        with self._lock:
            self._invalidated.add(step_name)
            self._invalidated.update(self._collect_downstream(step_name))

    # ------------------------------------------------------------------
    # Target resolution
    # ------------------------------------------------------------------

    def set_targets(self, targets: Optional[List[str]]) -> None:
        """
        Restrict execution to *targets* and their transitive dependencies.
        Pass None to run the full pipeline.
        """
        with self._lock:
            self._invalidated.clear()

        self.targets = list(targets or self.execution_order)
        if targets is None:
            self._steps_to_run = list(self.execution_order)
        else:
            if self.debug_mode:
                with self._lock:
                    self._invalidated.update(targets)
            self._steps_to_run = self._resolve_required_steps(targets)

        # Always re-run the final target even when cached
        if self._steps_to_run:
            self._mark_invalidated(self._steps_to_run[-1])

    def _resolve_required_steps(self, targets: List[str]) -> List[str]:
        """Return the minimal topologically-ordered subgraph needed for *targets*."""
        required: Set[str] = set()

        def collect(name: str) -> None:
            if name in required:
                return
            required.add(name)
            step = self.steps.get(name)
            if step is None:
                raise ValueError(f"Unknown step: '{name}'")
            for producer in self.reverse_graph.get(name, ()):
                collect(producer)

        for t in targets:
            if t not in self.steps:
                raise ValueError(f"Unknown step: '{t}'")
            collect(t)

        return [s for s in self.execution_order if s in required]

    def _find_producer(self, key: str) -> Optional[str]:
        for step in self.steps.values():
            if key in step.produces:
                return step.name
        return None

    # ------------------------------------------------------------------
    # Step execution
    # ------------------------------------------------------------------

    def _run_step(
        self,
        ctx,
        step: BaseStep,
        callback: Optional[Callable] = None,
    ) -> None:
        """Execute a single step, update hashes, and export outputs."""
        step_fingerprint = step.fingerprint(ctx)
        start = time.perf_counter()
        memory = ProcessMemoryMeasurement().start()
        status = "failed"

        if callback:
            callback("step_running", step.name)

        try:
            step.run(ctx)
            if hasattr(ctx, "cancellation"):
                ctx.cancellation.check()
            status = "success"
        finally:
            elapsed = time.perf_counter() - start
            memory_values = memory.stop()
            record_for_context(
                ctx,
                "step",
                step=step.name,
                status=status,
                duration_s=elapsed,
                available_cpus=available_cpu_count(),
                **memory_values,
            )

        logger.info(
            "[DAG] Finished '%s' in %.2fs (memory %.0f -> %.0f MB, peak %.0f MB)",
            step.name,
            elapsed,
            memory_values["process_rss_start_mb"],
            memory_values["process_rss_end_mb"],
            memory_values["process_peak_rss_mb"],
        )

        self._record_step_fingerprint(ctx, step, step_fingerprint)
        step.export(
            ctx,
            debug_mode=self.debug_mode,
            fingerprint=step_fingerprint,
        )

        if callback:
            callback("step_done", step.name, elapsed)

    @staticmethod
    def _record_step_fingerprint(ctx, step, step_fingerprint):
        record_step_fingerprint = getattr(ctx, "record_step_fingerprint", None)
        if record_step_fingerprint is not None:
            record_step_fingerprint(
                step.name,
                step.produces,
                step_fingerprint,
            )
            return
        ctx.metadata.setdefault("step_hashes", {})[step.name] = step_fingerprint
        set_artifact_fingerprints = getattr(ctx, "set_artifact_fingerprints", None)
        if set_artifact_fingerprints is not None:
            set_artifact_fingerprints(
                step.name,
                step.produces,
                step_fingerprint,
            )

    # ------------------------------------------------------------------
    # Public run interface
    # ------------------------------------------------------------------

    def run(
        self,
        ctx,
        targets: Optional[List[str]] = None,
        callback: Optional[Callable] = None,
    ) -> dict:
        """
        Execute the DAG, running independent steps in parallel.

        Parameters
        ----------
        ctx:
            Pipeline context (cache, metadata, …).
        targets:
            Optional list of step names to compute. Transitive dependencies
            are included automatically. Pass None to run the full pipeline.
        callback:
            Optional callable invoked with progress events:
            ``("step_start", name, index, total)``
            ``("step_running", name)``
            ``("step_done", name, elapsed)``
            ``("step_skipped", name)``
        """
        if self._steps_to_run is None:
            self.set_targets(targets)

        steps_to_run = self._steps_to_run
        waves = self.build_execution_waves(steps_to_run)

        if self.max_workers == 1:
            logger.info(
                "[DAG] Serial execution plan: %d step(s) — %s "
                "(dependency graph: %d level(s))",
                len(steps_to_run),
                steps_to_run,
                len(waves),
            )
        else:
            logger.info(
                "[DAG] Parallel execution plan: %d dependency wave(s), "
                "%d step(s) — %s",
                len(waves),
                len(steps_to_run),
                waves,
            )

        report = {}
        self._steps_to_run = None

        def execute(name, index):
            if hasattr(ctx, "cancellation"):
                ctx.cancellation.check()
            try:
                return self._execute_step_in_run(ctx, name, index, len(steps_to_run), callback)
            except OperationCancelled:
                ctx.discard_step(name, self.steps[name].produces)
                raise
            except Exception as error:
                logger.exception("[DAG] Step '%s' failed", name)
                return {"status": "failed", "error": f"{type(error).__name__}: {error}"}

        for wave_index, wave in enumerate(waves):
            ready = []
            for name in wave:
                blockers = sorted(parent for parent in self.reverse_graph.get(name, ())
                                  if report[parent]["status"] in ("failed", "blocked"))
                if blockers:
                    report[name] = {"status": "blocked", "blocked_by": blockers}
                else:
                    ready.append(name)

            if ready:
                workers = min(len(ready), self.max_workers or available_cpu_count())
                record_for_context(ctx, "dag_wave", wave=wave_index, ready_steps=len(ready),
                                   effective_workers=workers, configured_workers=self.max_workers)
                start = len(report)
                if workers == 1:
                    for index, name in enumerate(ready, start):
                        report[name] = execute(name, index)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as executor:
                        futures = {executor.submit(execute, name, index): name
                                   for index, name in enumerate(ready, start)}
                        for future in as_completed(futures):
                            report[futures[future]] = future.result()

            # Discard partial writes and stale descendants before the next wave.
            for name in wave:
                if report[name]["status"] in ("failed", "blocked"):
                    ctx.discard_step(name, self.steps[name].produces)
                    if callback:
                        callback("step_" + report[name]["status"], name)

        with self._lock:
            self._invalidated.clear()
        return report

    def _execute_step_in_run(
        self,
        ctx,
        step_name: str,
        index: int,
        total: int,
        callback: Optional[Callable],
    ) -> dict:
        """Decide whether to run or skip a step, then act accordingly."""
        step = self.steps[step_name]

        if callback:
            callback("step_start", step_name, index, total)

        with self._lock:
            is_invalidated = step_name in self._invalidated

        if is_invalidated:
            logger.info(f"[DAG] Running (invalidated): '{step_name}'")
            self._run_step(ctx, step, callback=callback)
            self._mark_invalidated(step_name)  # propagate to downstream
            return {"status": "succeeded"}

        if not self._should_run(step, ctx):
            logger.info(
                "[DAG] Skipping (valid cache): '%s'; exporting cached outputs",
                step_name,
            )

            step_fingerprint = step.fingerprint(ctx)
            self._record_step_fingerprint(ctx, step, step_fingerprint)
            step.export(
                ctx,
                debug_mode=self.debug_mode,
                fingerprint=step_fingerprint,
            )
            if callback:
                callback("step_skipped", step_name)
            return {"status": "cached"}

        logger.info(f"[DAG] Running step: '{step_name}'")
        self._run_step(ctx, step, callback=callback)
        return {"status": "succeeded"}
