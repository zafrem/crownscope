"""`python -m crownscope ...` runs the same command line as the `crownscope` script."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
