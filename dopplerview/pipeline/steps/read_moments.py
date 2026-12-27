import h5py

from dopplerview.pipeline.step import BaseStep
from dopplerview.input_output.h5_file import read_bands


class ReadMomentsStep(BaseStep):
    requires = {"input_file"}
    produces = {"moment0", "moment1", "moment2", "LF_M0", "HF_M0"}
    name = "read_moments"
    fingerprint_schema_version = 3  # Invalidate old band-index selections and their descendants.

    def _relevant_config(self, ctx):
        return {}

    def read_holo(self, file_path):
        pass

    def _read_required_moment(self, h5_file, names):
        last_error = KeyError(names)
        for name in names:
            if name not in h5_file:
                continue
            try:
                dataset = h5_file[name]
                if dataset.ndim != 3 or not all(dataset.shape) or dataset.dtype.kind not in "iuf":
                    raise ValueError(f"{name} must be a nonempty real 3-D (frame, y, x) video")
                return dataset[()]
            except Exception as exc:
                last_error = exc
        message = f"Cannot read {names} from '{h5_file.filename}'"
        self.logger.error(message)
        raise RuntimeError(message) from last_error

    def read_hdf5(self, file_path):
        self.logger.info(f"    - Reading the HDF5 file: {file_path}")
        M0, M1, M2, LF_M0, HF_M0 = None, None, None, None, None

        try:
            with h5py.File(file_path, "r") as f:
                self.logger.info(f"    - Available datasets in the HDF5 file: {list(f.keys())}")

                self.logger.info("    - Reading the M0 data")
                M0 = self._read_required_moment(f, ["moment0", "M0"])

                self.logger.info("    - Reading the M1 data")
                M1 = self._read_required_moment(f, ["moment1", "M1"])

                self.logger.info("    - Reading the M2 data")
                M2 = self._read_required_moment(f, ["moment2", "M2"])

                if M1.shape != M0.shape or M2.shape != M0.shape:
                    raise ValueError(
                        f"Moment videos must share (frame, y, x) shape, got "
                        f"{M0.shape}, {M1.shape}, {M2.shape}."
                    )
                bands = read_bands(f, expected_shape=M0.shape)
                if bands:
                    (low_name, LF_M0), (high_name, HF_M0) = bands
                    self.logger.info("Using %s as LF_M0 and %s as HF_M0", low_name, high_name)

        except Exception as e:
            self.logger.info(f"ID: {type(e).__name__}")
            raise

        return M0, M1, M2, LF_M0, HF_M0

    def run(self, ctx):
        input_file = ctx.require("input_file")
        M0, M1, M2, LF_M0, HF_M0 = self.read_hdf5(input_file)
        ctx.set("moment0", M0)
        ctx.set("moment1", M1)
        ctx.set("moment2", M2)
        # Required context keys can carry None for moment-only exports.
        ctx.set("LF_M0", LF_M0)
        ctx.set("HF_M0", HF_M0)

        ctx.output_manager.output(self.name, "moment0", M0, "video")
