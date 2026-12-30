#!/usr/bin/env python
"""Django management CLI for the greenfield SECUENCE backend."""

import os
import sys
from pathlib import Path

# Ensure repo root (ml_engine, nlp_engine, rag_engine, correlation_engine, intelligence_engine)
# is importable alongside backend apps.
BACKEND_DIR = Path(__file__).resolve().parent
REPO_ROOT = BACKEND_DIR.parent
for path in (str(BACKEND_DIR), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)


def main() -> None:
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "secuence_backend.settings")
    from django.core.management import execute_from_command_line

    execute_from_command_line(sys.argv)


if __name__ == "__main__":
    main()
