"""Fail-closed pyplot shim used only to satisfy ACANET's unused import."""


def __getattr__(name):
    raise RuntimeError(f"Plotting is disabled for this experiment (pyplot.{name})")
