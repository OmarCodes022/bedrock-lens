try:
    from importlib.metadata import PackageNotFoundError, version

    __version__ = version("bedrock-lens")
except PackageNotFoundError:  # running from a source checkout without install
    __version__ = "0.0.0+unknown"
