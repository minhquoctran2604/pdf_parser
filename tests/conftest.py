import sys
from pathlib import Path

# When the repo is extracted as `pdf_parser/`, the package is importable as
# `pdf_parser.*` only from the parent of the repo folder. Add both paths so the
# tests run from the zip, a clone, or the parent folder.
REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = REPO_ROOT.parent
for _path in (REPO_ROOT, PACKAGE_PARENT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
