from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any

from fastapi import Depends, Request

from ragglet.api.library import ConfigLibrary
from ragglet.api.settings import ServerSettings
from ragglet.jobs.protocol import JobManager
from ragglet.registry.inspect import QueryInspector
from ragglet.registry.protocol import Registry


@dataclass
class Services:
    """Server resources shared by all requests in one application."""

    settings: ServerSettings
    scenarios: ConfigLibrary
    profiles: ConfigLibrary
    jobs: JobManager
    registry: Registry
    compute: dict[str, Any] | None = None  # Compute predicted_compute() lazily, once.
    query_inspector: QueryInspector | None = None  # Load dataset and Qdrant query-detail sources lazily.


def get_services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


Svc = Annotated[Services, Depends(get_services)]
