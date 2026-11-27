class StageTimeout(Exception):
    def __init__(self, stage: str):
        super().__init__(f"Timeout at stage: {stage}")
        self.stage = stage


class SourceNetworkTimeout(Exception):
    """A search HTTP-client timeout, distinct from query-budget cancellation."""


class SourceUnavailable(Exception):
    """An expected retrieval failure: connection error or HTTP 502/503/504."""


class ServiceUnavailable(Exception):
    """No service response due to connection failure or timeout; excludes HTTP error responses."""

    def __init__(self, endpoint: str, reason: str):
        super().__init__(f"{endpoint}: {reason}")
        self.endpoint = endpoint
        self.reason = reason
