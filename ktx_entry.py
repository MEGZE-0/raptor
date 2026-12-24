"""PyInstaller / pip entry point for KineT-rex Super (`ktx`)."""
import sys

from ktx.cli import main

if __name__ == "__main__":
    sys.exit(main())
