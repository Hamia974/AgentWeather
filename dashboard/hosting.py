"""Hosting support (Day 28): settings from the hosting platform's secrets store, without Streamlit, so it can be tested.

On Streamlit Community Cloud the secrets are typed into the app's settings and reach the app as st.secrets.
The project reads its settings from environment variables (src/utils/config.py), so app.py copies the few the
dashboard needs into the environment before anything else is imported. Only these names are copied: the dashboard
reads and never needs the keys of the collectors or the LLM. A value that is already set (a local .env) wins.
Values are never printed or logged; only names are returned.
"""
import os

ALLOWED = ("HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "AGENTWEATHER_DASHBOARD_MODE")


def apply_secrets(secrets, environ=None):
    """Copies the allowed settings from `secrets` (a mapping, e.g. st.secrets) into the environment.
    Returns the names that were copied. A missing or unreadable store is treated as empty."""
    environ = os.environ if environ is None else environ
    copied = []
    for name in ALLOWED:
        try:
            value = secrets.get(name) if secrets is not None else None
        except Exception:      # st.secrets raises when there is no secrets file at all
            return copied
        if value is None or not str(value).strip() or environ.get(name):
            continue
        environ[name] = str(value).strip()
        copied.append(name)
    return copied
