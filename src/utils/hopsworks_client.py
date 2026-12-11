"""Connect to Hopsworks once and reuse the connection."""
import hopsworks

from src.utils.config import HOPSWORKS_API_KEY, HOPSWORKS_PROJECT

_project = None


def get_project():
    global _project
    if _project is None:
        kwargs = {"api_key_value": HOPSWORKS_API_KEY}
        if HOPSWORKS_PROJECT:
            kwargs["project"] = HOPSWORKS_PROJECT
        _project = hopsworks.login(**kwargs)
    return _project


def get_feature_store():
    return get_project().get_feature_store()