"""Display formatted matched-erasure PixArt-alpha 6-split comparative benchmark and paired bootstrap test results."""

import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).parent))

from scripts.scratch_pixart_table import main

if __name__ == "__main__":
    main()
