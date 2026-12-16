"""API entrypoint."""

from __future__ import annotations

import uvicorn

from visionops.api.app import create_app
from visionops.config import get_settings
from visionops.logs import configure_logging

settings = get_settings()
configure_logging(settings.log_level, settings.log_json)
app = create_app(settings)


def cli() -> None:
    uvicorn.run(
        "visionops.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        proxy_headers=True,
        log_config=None,
    )


if __name__ == "__main__":
    cli()
