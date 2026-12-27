from dopplerview.pipeline.step import BaseStep
from abc import abstractmethod


class VesselSegmentationStep(BaseStep):
    @abstractmethod
    def get_vessel_mask(self, ctx):
        pass

    @abstractmethod
    def clean_vessel_mask(self, raw_mask, ctx):
        pass
