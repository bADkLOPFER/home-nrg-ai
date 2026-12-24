"""Run the dashboard with uvicorn; pressing q in the terminal stops the server."""

import os
import select
import sys
import threading

import uvicorn


def _watch_for_quit(server: uvicorn.Server) -> None:
    while not server.should_exit:
        ready, _, _ = select.select([sys.stdin], [], [], 0.2)
        if ready and sys.stdin.read(1).lower() == "q":
            server.should_exit = True


def main() -> None:
    server = uvicorn.Server(
        uvicorn.Config(
            "modules.visualization.app:app",
            host=os.getenv("DASHBOARD_HOST", "127.0.0.1"),
            port=int(os.getenv("DASHBOARD_PORT", "8000")),
        )
    )
    if not sys.stdin.isatty():
        server.run()
        return

    import termios
    import tty

    descriptor = sys.stdin.fileno()
    saved_settings = termios.tcgetattr(descriptor)
    print("Dashboard läuft. Zum Beenden q drücken.", flush=True)
    try:
        tty.setcbreak(descriptor)
        threading.Thread(target=_watch_for_quit, args=(server,), daemon=True).start()
        server.run()
    finally:
        server.should_exit = True
        termios.tcsetattr(descriptor, termios.TCSADRAIN, saved_settings)


if __name__ == "__main__":
    main()
