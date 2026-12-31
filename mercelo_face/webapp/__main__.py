"""`python -m mercelo_face.webapp` (or `synerva`) starts the local web app."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Synerva web app")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on (default: this machine only)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--allow-host",
        action="append",
        default=[],
        help="extra Host name to accept, e.g. the name you reach a remote machine by (repeatable)",
    )
    args = parser.parse_args()

    try:
        import uvicorn

        from .pipeline import missing_requirements
        from .server import create_app
    except ImportError as exc:
        raise SystemExit(f"The web app needs extra packages: pip install -e '.[app]' ({exc})") from exc

    for problem in missing_requirements():
        print(f"WARNING: {problem}")
    if args.host not in ("127.0.0.1", "localhost"):
        print("WARNING: the app has no login. Anyone who can reach this address can use it.")

    hosts = ["localhost", "127.0.0.1", *args.allow_host]
    print(f"Synerva is running at http://localhost:{args.port}")
    uvicorn.run(create_app(allowed_hosts=hosts), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
