"""Fail-closed matplotlib shim: experiments are numerical and create no figures."""


def __getattr__(name):
    raise RuntimeError(f"Plotting is disabled for this experiment (matplotlib.{name})")
