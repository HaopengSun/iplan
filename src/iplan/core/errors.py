"""Error types shared across iplan. The CLI maps each to an exit code."""


class IplanError(Exception):
    """Base class for errors iplan reports to the user in one line."""

    exit_code = 1


class ConfigError(IplanError):
    exit_code = 2


class DataUnavailable(IplanError):
    exit_code = 3


class InsufficientHistory(DataUnavailable):
    pass


class StoreLocked(IplanError):
    pass


class StrategyError(IplanError):
    pass
