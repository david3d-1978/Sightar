"""Legacy command. Prefer python -m apps.gateway.server."""
import _bootstrap  # noqa: F401
from apps.gateway.server import main

if __name__ == "__main__":
    main()
