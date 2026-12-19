"""Load a reviewed Regression candidate and predict without refitting."""
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
import json
from pathlib import Path
import platform
from threading import Lock
import warnings


from .inference import PROJECT_ROOT

MODEL = PROJECT_ROOT / "models/regression_candidate.joblib"
MANIFEST = PROJECT_ROOT / "webapp/regression_manifest.json"
EXPECTED_HASH = "5d9c9e69713fc133be7f5c9768610b65855a87cc5d4486658b30631747bfd0de"


class RegressionService:
    def __init__(self, path=MODEL, manifest=MANIFEST):
        self.path, self.manifest = Path(path), Path(manifest)
        self.pipeline = None
        self.reason = "Regression artifact not initialized"
        self._lock = Lock()

    @property
    def available(self):
        return self.pipeline is not None

    def initialize(self):
        if self.pipeline is not None:
            return
        try:
            import joblib
            import numpy as np
            from sklearn.exceptions import InconsistentVersionWarning
            from sklearn.linear_model import Lasso
            manifest = json.loads(self.manifest.read_text(encoding="utf-8"))
            artifact = manifest["artifact"]
            if (artifact["sha256"] != EXPECTED_HASH or manifest["target"] != "spend_next_90d"
                    or manifest["unit"] != "EUR" or manifest["selected_alpha"] != 100
                    or manifest["prediction_start"] != "2025-05-24"
                    or manifest["python"] != platform.python_version()
                    or manifest["verified_runtime_versions"] != {"numpy": "2.5.5", "pandas": "3.1.1"}
                    or any(version(k) != manifest["verified_runtime_versions"].get(k, v)
                           for k, v in manifest["versions"].items())):
                raise ValueError("Incompatible Regression manifest")
            payload = self.path.read_bytes()
            if sha256(payload).hexdigest() != EXPECTED_HASH or len(payload) != artifact["bytes"]:
                raise ValueError("Regression artifact hash or size mismatch")
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                pipeline = joblib.load(BytesIO(payload))
            if (pipeline.task != "regression" or pipeline.model_name != "lasso"
                    or type(pipeline.model) is not Lasso or pipeline.model.alpha != 100
                    or pipeline.selected_features_ != manifest["selected_features"]
                    or list(pipeline.model.feature_names_in_) != manifest["selected_features"]
                    or np.count_nonzero(pipeline.model.coef_) != manifest["nonzero_coefficients"]
                    or pipeline.features.numeric.preprocessor.history_.purchase_date.max()
                       + __import__("pandas").Timedelta(days=90)
                       >= __import__("pandas").Timestamp(manifest["prediction_start"])):
                raise ValueError("Incompatible fitted Regression state")
            self.pipeline = pipeline
            self.reason = "Regression candidate available"
        except Exception:
            self.pipeline = None
            self.reason = "Regression candidate missing or incompatible"

    def predict(self, frame):
        if not self.available:
            raise RuntimeError(self.reason)
        import numpy as np
        with self._lock:
            values = np.asarray(self.pipeline.predict(frame), dtype=float)
        if values.shape != (len(frame),) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid Regression predictions")
        return values
