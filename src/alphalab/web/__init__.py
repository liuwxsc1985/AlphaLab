"""AlphaLab lightweight local web management console."""

from __future__ import annotations

__all__ = ["run_web_server"]


def run_web_server(host: str = "127.0.0.1", port: int = 8080, open_browser: bool = False) -> None:
    from alphalab.web.server import serve

    serve(host=host, port=port, open_browser=open_browser)
