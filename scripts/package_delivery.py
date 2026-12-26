from __future__ import annotations

import configparser
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

EXCLUDED_DIRS = {
    ".git", ".github", ".venv", "venv", "__pycache__", ".pytest_cache",
    ".mypy_cache", "logs", "debug", "dist", "build", "scripts",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".zip"}
REQUIRED_FILES = (
    "main.py",
    "engine/detector.py",
    "engine/advisor.py",
    "engine/evaluator.py",
    "game/rules.py",
    "config.ini",
    "requirements.txt",
    "start.bat",
    "VERSION",
)


def main() -> int:
    version_path = ROOT / "VERSION"
    config_path = ROOT / "config.ini"
    if not version_path.is_file() or not config_path.is_file():
        raise SystemExit("VERSION or config.ini is missing.")

    version = version_path.read_text(encoding="utf-8").strip()
    if not version:
        raise SystemExit("VERSION is empty.")

    config = configparser.ConfigParser()
    config.read(config_path, encoding="utf-8")
    if not config.has_option("advisor", "enabled"):
        raise SystemExit("config.ini has no [advisor] enabled setting.")
    advisor_enabled = config.getboolean("advisor", "enabled")

    mode_slug = "VISION_DURAK_AI" if advisor_enabled else "VISUAL_ONLY"
    mode_label = "vision + durak ai" if advisor_enabled else "vision only"
    prefix = f"Card_Screen_Vision_v{version}_{mode_slug}"
    DIST.mkdir(parents=True, exist_ok=True)
    archive_path = DIST / f"{prefix}.zip"

    missing = [name for name in REQUIRED_FILES if not (ROOT / name).is_file()]
    if missing:
        raise SystemExit("Required release files missing: " + ", ".join(missing))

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
            if path.name in {".DS_Store", "Thumbs.db", "DELIVERY_VARIANT.txt"}:
                continue
            archive.write(path, (Path(prefix) / relative).as_posix())
            included += 1

        archive.writestr(
            f"{prefix}/BUILD_MODE.txt",
            mode_label + "\n",
        )

    if included == 0 or not archive_path.is_file():
        raise SystemExit("Release ZIP was not created.")

    with zipfile.ZipFile(archive_path, "r") as archive:
        broken = archive.testzip()
        if broken:
            raise SystemExit(f"ZIP CRC check failed for {broken}")

        names = set(archive.namelist())
        missing_in_archive = [
            f"{prefix}/{name}" for name in REQUIRED_FILES
            if f"{prefix}/{name}" not in names
        ]
        if missing_in_archive:
            raise SystemExit(
                "Required files missing from ZIP: " + ", ".join(missing_in_archive)
            )

        packaged_config = configparser.ConfigParser()
        packaged_config.read_string(
            archive.read(f"{prefix}/config.ini").decode("utf-8")
        )
        packaged_enabled = packaged_config.getboolean("advisor", "enabled")
        if packaged_enabled != advisor_enabled:
            raise SystemExit("Advisor setting changed while packaging.")

        packaged_mode = archive.read(
            f"{prefix}/BUILD_MODE.txt"
        ).decode("utf-8").strip()
        if packaged_mode != mode_label:
            raise SystemExit("BUILD_MODE manifest validation failed.")

    print(f"RELEASE_ZIP={archive_path}")
    print(f"VERSION={version}")
    print(f"BUILD_MODE={mode_label}")
    print(f"ADVISOR_ENABLED={str(advisor_enabled).lower()}")
    print(f"FILES_INCLUDED={included + 1}")
    print(f"ZIP_BYTES={archive_path.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
