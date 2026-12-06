"""Allow ``python -m casetrace`` to launch the CLI."""

from .cli import app

if __name__ == "__main__":  # pragma: no cover
    app()
