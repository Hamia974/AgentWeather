"""Model registry access. Two backends with the same two methods:
- HopsworksRegistry: the real Model Registry (one registered model per metric).
- LocalRegistry: plain folders in models/registry_local (for tests, or if uploads fail).

latest(metric)   -> (version, bundle) or None if there is no champion yet
register(...)    -> new version number
The champion of a metric is always its newest version, because we only
register a new version when it beats the current champion.
"""
import shutil
from pathlib import Path

import joblib

MODEL_PREFIX = "agentweather_"


class LocalRegistry:
    def __init__(self, root="models/registry_local"):
        self.root = Path(root)

    def latest(self, metric):
        folder = self.root / metric
        files = sorted(folder.glob("v*.joblib"), key=lambda p: int(p.stem[1:])) if folder.exists() else []
        if not files:
            return None
        return int(files[-1].stem[1:]), joblib.load(files[-1])

    def register(self, metric, bundle, metrics, description):
        folder = self.root / metric
        folder.mkdir(parents=True, exist_ok=True)
        current = self.latest(metric)
        version = (current[0] if current else 0) + 1
        joblib.dump(bundle, folder / f"v{version}.joblib", compress=3)
        return version


class HopsworksRegistry:
    def __init__(self):
        from src.utils.hopsworks_client import get_project

        self.mr = get_project().get_model_registry()

    def latest(self, metric):
        name = MODEL_PREFIX + metric
        try:
            models = self.mr.get_models(name)
        except Exception as error:
            text = str(error).lower()
            if any(s in text for s in ("not found", "no model", "does not exist", "404")):
                return None  # this metric has no model yet
            raise  # a real problem (network, permissions): do not guess
        if not models:
            return None
        model = max(models, key=lambda m: m.version)
        folder = Path(model.download())
        bundle_path = next(folder.rglob("bundle.joblib"))
        return model.version, joblib.load(bundle_path)

    def register(self, metric, bundle, metrics, description):
        upload_dir = Path("models/registry_upload") / metric
        shutil.rmtree(upload_dir, ignore_errors=True)
        upload_dir.mkdir(parents=True)
        joblib.dump(bundle, upload_dir / "bundle.joblib", compress=3)

        clean = {k: float(v) for k, v in metrics.items() if v is not None}
        model = self.mr.python.create_model(
            name=MODEL_PREFIX + metric, metrics=clean, description=description
        )
        model.save(str(upload_dir))
        return model.version


def get_registry(local=False):
    return LocalRegistry() if local else HopsworksRegistry()