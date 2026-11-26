"""Minimal no-plot compatibility layer for ACANET's import-time style call."""


def set(*args, **kwargs):  # noqa: A001 - mirrors seaborn.set
    return None


def __getattr__(name):
    raise RuntimeError(f"Plotting is disabled for this experiment (seaborn.{name})")
