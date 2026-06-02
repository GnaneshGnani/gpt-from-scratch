import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_DIR / "src"

for path in [PROJECT_DIR, SRC_DIR]:
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)

