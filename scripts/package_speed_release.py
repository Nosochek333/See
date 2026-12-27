from __future__ import annotations

import configparser
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"

EXCLUDED_DIRS = {
    ".git",
    ".github",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    "logs",
    "debug",
    "dist",
    "build",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".zip"}
REQUIRED_FILES = (
    "main.py",
    "engine/detector.py",
    "engine/screen_capture.py",
    "engine/evaluator.py",
    "game/rules.py",
    "config.ini",
    "requirements.txt",
    "start.bat",
    "VERSION",
)


def config_for_mode(source: str, advisor_enabled: bool) -> str:
    """Change only [advisor].enabled while preserving the rest of config.ini."""
    lines = source.splitlines()
    section = ""
    changed = False

    for index, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].strip().lower()
            continue

        if section == "advisor" and "=" in line:
            key = line.split("=", 1)[0].strip().lower()
            if key == "enabled":
                prefix = line.split("=", 1)[0]
                lines[index] = f"{prefix}= {'true' if advisor_enabled else 'false'}"
                changed = True
                break

    if not changed:
        raise ValueError("config.ini has no [advisor] enabled setting")

    result = "\n".join(lines) + "\n"
    parser = configparser.ConfigParser()
    parser.read_string(result)
    if parser.getboolean("advisor", "enabled") is not advisor_enabled:
        raise ValueError("Advisor setting did not validate after packaging")
    return result


def build_archive(version: str, advisor_enabled: bool, config_text: str) -> Path:
    mode_slug = "VISION_DURAK_AI" if advisor_enabled else "VISUAL_ONLY"
    mode_label = "vision + durak ai" if advisor_enabled else "vision only"
    prefix = f"Card_Screen_Vision_v{version}_{mode_slug}"
    archive_path = DIST / f"{prefix}.zip"

    missing = [name for name in REQUIRED_FILES if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError("Required release files missing: " + ", ".join(missing))

    included = 0
    with zipfile.ZipFile(
        archive_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=8,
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

            archive_name = (Path(prefix) / relative).as_posix()
            data = (
                config_text.encode("utf-8")
                if relative.as_posix() == "config.ini"
                else path.read_bytes()
            )
            archive.writestr(archive_name, data)
            included += 1

        archive.writestr(
            f"{prefix}/BUILD_MODE.txt",
            mode_label + "\n",
        )

    if included == 0 or not archive_path.is_file():
        raise RuntimeError(f"Archive was not created: {archive_path}")

    with zipfile.ZipFile(archive_path, "r") as archive:
        broken = archive.testzip()
        if broken:
            raise RuntimeError(f"ZIP CRC check failed for {broken}")

        names = set(archive.namelist())
        missing_in_archive = [
            f"{prefix}/{name}"
            for name in REQUIRED_FILES
            if f"{prefix}/{name}" not in names
        ]
        if missing_in_archive:
            raise RuntimeError(
                "Required files missing from ZIP: " + ", ".join(missing_in_archive)
            )

        packaged_config = configparser.ConfigParser()
        packaged_config.read_string(
            archive.read(f"{prefix}/config.ini").decode("utf-8")
        )
        actual_setting = packaged_config.getboolean("advisor", "enabled")
        if actual_setting is not advisor_enabled:
            raise RuntimeError("Packaged advisor setting is incorrect")

        actual_mode = archive.read(
            f"{prefix}/BUILD_MODE.txt"
        ).decode("utf-8").strip()
        if actual_mode != mode_label:
            raise RuntimeError("BUILD_MODE manifest validation failed")

    print(
        f"RELEASE_ZIP={archive_path}\n"
        f"BUILD_MODE={mode_label}\n"
        f"FILES_INCLUDED={included + 1}\n"
        f"ZIP_BYTES={archive_path.stat().st_size}"
    )
    return archive_path


def main() -> int:
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    if not version:
        raise ValueError("VERSION is empty")

    original_config = (ROOT / "config.ini").read_text(encoding="utf-8")
    DIST.mkdir(parents=True, exist_ok=True)

    visual_config = config_for_mode(original_config, advisor_enabled=False)
    ai_config = config_for_mode(original_config, advisor_enabled=True)

    visual_zip = build_archive(version, False, visual_config)
    ai_zip = build_archive(version, True, ai_config)

    if visual_zip.read_bytes() == ai_zip.read_bytes():
        raise RuntimeError("Visual-only and AI release archives unexpectedly match")

    print(f"VISUAL_ONLY={visual_zip}")
    print(f"VISION_DURAK_AI={ai_zip}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
