"""Investment Plan: test trading strategies on history and plan real trades."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("iplan")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0"
