try:
    from importlib.metadata import version
    __version__ = version("leafcutter")
except Exception: # not installed, e.g. scripts run straight from a clone
    __version__ = "unknown"
