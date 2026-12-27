from dopplerview.pipeline.step import NestedStep

from dopplerview.pipeline.steps.pre_artery_mask import PreArteryMaskStep
from dopplerview.pipeline.steps.temporal_cues import ComputeTemporalCuesStep


class PulseAnalysisStep(NestedStep):
    name = "pulse_analysis"

    def __init__(self):
        self.substeps = [
            PreArteryMaskStep(),
            ComputeTemporalCuesStep()
        ]
        super().__init__()
