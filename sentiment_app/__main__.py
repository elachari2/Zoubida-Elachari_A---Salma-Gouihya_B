"""Point d'entrée du paquet : python -m sentiment_app ..."""

import sys

from sentiment_app.cli import main

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
