from __future__ import annotations

import re
import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

EXCLUDED_DIRS = {
    ".git", ".github", ".venv", "venv", "__pycache__", ".pytest_cache",
    ".mypy_cache", "logs", "debug", "dist",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".zip"}


def main() -> int:
    version_path = ROOT / "VERSION"
    mode_path = ROOT / "BUILD_MODE.txt"
    if not version_path.is_file() or not mode_path.is_file():
        raise SystemExit("VERSION or BUILD_MODE.txt is missing.")

    version = version_path.read_text(encoding="utf-8").strip()
    mode = mode_path.read_text(encoding="utf-8").strip().lower()
    if mode not in {"vision only", "vision + durak ai"}:
        raise SystemExit(f"Unsupported BUILD_MODE.txt value: {mode!r}")

    mode_slug = "vision_only" if mode == "vision only" else "vision_durak_ai"
    archive_name = f"Card_Screen_Vision_v{version}_{mode_slug}.zip"
    DIST.mkdir(parents=True, exist_ok=True)
    archive_path = DIST / archive_name
    prefix = f"Card_Screen_Vision_v{version}_{mode_slug}"

    included = 0
    with zipfile.ZipFile(
        archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=8
    ) as archive:
        for path in sorted(ROOT.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(ROOT)
            if any(part in EXCLUDED_DIRS for part in relative.parts):
                continue
            if path.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            if path.name in {".DS_Store", "Thumbs.db"}:
                continue
            archive_name_in_zip = (Path(prefix) / relative).as_posix()
            archive.write(path, archive_name_in_zip)
            included += 1

    if included == 0 or not archive_path.is_file():
        raise SystemExit("Release ZIP was not created.")
    with zipfile.ZipFile(archive_path, "r") as archive:
        broken = archive.testzip()
        if broken:
            raise SystemExit(f"ZIP CRC check failed for {broken}")
        names = archive.namelist()
        required = [
            f"{prefix}/main.py",
            f"{prefix}/engine/detector.py",
            f"{prefix}/engine/advisor.py",
            f"{prefix}/config.ini",
            f"{prefix}/start.bat",
            f"{prefix}/BUILD_MODE.txt",
        ]
        missing = [name for name in required if name not in names]
        if missing:
            raise SystemExit("Required release files missing: " + ", ".join(missing))
        config = archive.read(f"{prefix}/config.ini").decode("utf-8")
        expected = "true" if mode == "vision + durak ai" else "false"
        match = re.search(r"(?im)^\s*enabled\s*=\s*(true|false)\s*$", config)
        if not match or match.group(1).lower() != expected:
            raise SystemExit(
                f"Advisor mode mismatch: expected enabled={expected}"
            )

    print(f"RELEASE_ZIP={archive_path}")
    print(f"BUILD_MODE={mode}")
    print(f"FILES_INCLUDED={included}")
    print(f"ZIP_BYTES={archive_path.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
