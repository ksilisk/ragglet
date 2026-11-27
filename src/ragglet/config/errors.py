from __future__ import annotations


class FieldError(ValueError):
    """
    A model-validator error tied to a field. path is relative to the validator's model (e.g. model
    in RerankConfig or metrics.quality.k in ScenarioConfig). The API appends it to Pydantic's loc.
    """

    def __init__(self, path: str, message: str):
        super().__init__(message)
        self.path = path
