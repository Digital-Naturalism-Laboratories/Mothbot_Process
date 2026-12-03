#!/usr/bin/env python3
"""
Make a mini copy of a Mothbox project, to send to someone helping debug it.

Point it at a project folder (or a folder of projects). It writes one zip that keeps
the whole folder structure but almost none of the bulk:

  - every folder that holds photos keeps ONE photo (a shrunk copy), plus that photo's
    detection files and patches. It picks a photo that has detections when the
    folder has one;
  - the _processed records are copied whole (dataset.json, 02_records,
    03_classifications, sessions.json, deployment.json), and so are other data files
    up to 5 MB (field sheets, CSVs, notes). Bigger ones, like downloaded species
    lists, are only listed;
  - listing.tsv lists every file in the real project (path, size, date modified), and
    tree.txt shows every folder with how many photos, detections and patches it holds.

It only reads the project; nothing in it is changed. The zip goes in the folder you
run the command from (or --out), never inside the project.

In Mothbot Process, "Need help? Export a mini-dataset for debugging" at the bottom of
the app does the same and saves the zip in Downloads. This file needs nothing else
from Process, so it can also be sent on its own and run with any Python.

Needs only Python 3.8+. With Pillow installed, kept photos are shrunk to 1600 pixels;
without it, each kept photo becomes a tiny grey stand-in that keeps the photo's EXIF
(capture time, device details).

Windows (PowerShell or Command Prompt):
    py make_mini_project.py "F:\\Datasets\\Aquabugs"
macOS / Linux:
    python3 make_mini_project.py ~/Desktop/Aquabugs

Options:
    --photos-per-folder N   photos to keep in each folder (default 1)
    --full-size-photos      keep the kept photos at full size
    --all-detections        keep every photo's detection files (small text), not just
                            the kept photos'
    --with-backups          include _processed/_backups (older copies of records)
    --max-data-mb N         copy other data files up to N MB (default 5)
    --with-nobg             include the kept photos' background-removed patches (big PNGs)
    --out FOLDER            where to write the zip
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import platform
import sys
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime

VERSION = "2026-12-03"

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dng", ".heic", ".cr2", ".nef", ".arw"}
JPEG_EXTS = {".jpg", ".jpeg"}
# Data files are copied whole: records, metadata, notes.
DATA_EXTS = {".json", ".ndjson", ".csv", ".tsv", ".txt", ".md", ".yaml", ".yml", ".log", ".ini", ".cfg", ".toml", ".xml", ".parquet"}
SKIP_FILES = {".ds_store", "thumbs.db", "desktop.ini"}
PROCESSED = "_processed"
BACKUPS = "_backups"
PATCHES = "patches"
# `<photo>_botdetection.json`, and Process's per-model copies `<photo>_botdetection_<model>.json`.
DETECTION_MARKERS = ("_botdetection", "_identified", "_humandetection")
# Record files: always copied whole, whatever their size.
RECORD_FOLDERS = {"02_records", "03_classifications"}
RECORD_NAMES = {
    "dataset.json", "sessions.json", "deployment.json", "mothbox-project.json", "session-folders.json",
    "adapter-report.json", "mothbox-records-to-move.json", "mothbox-combine-journal.json", "calibration.json",
}
SHRUNK_SIZE = 1600
# Other kept photos (PNG, TIFF, raw) are copied only up to this size.
MAX_UNSHRUNK_PHOTO = 10 * 1024 * 1024

# An 8x8 grey JPEG, the stand-in for a kept photo when Pillow isn't installed.
GREY_JPEG = base64.b64decode(
    "/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDABALDA4MChAODQ4SERATGCgaGBYWGDEjJR0oOjM9PDkzODdASFxOQERXRTc4UG1RV19iZ2hnPk1x"
    "eXBkeFxlZ2P/2wBDARESEhgVGC8aGi9jQjhCY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2NjY2P/wAAR"
    "CAAIAAgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEG"
    "E1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWG"
    "h4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEB"
    "AQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYk"
    "NOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0"
    "tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwAooooA/9k="
)


@dataclass
class FileInfo:
    rel: str  # path inside the project, with "/"
    size: int
    mtime: float
    kind: str = "other"  # photo | derived-image | detection | data | other
    owner: str | None = None  # the photo stem a per-photo file belongs to
    action: str = "listed"  # listed | copied | shrunk | stand-in


@dataclass
class Scan:
    root: str
    files: list[FileInfo] = field(default_factory=list)
    dirs: list[str] = field(default_factory=list)
    skipped_dirs: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def long_path(path: str) -> str:
    """Windows refuses paths over 260 characters unless they're written \\\\?\\C:\\..."""
    if os.name == "nt":
        path = os.path.abspath(path)
        if not path.startswith("\\\\?\\"):
            path = "\\\\?\\UNC\\" + path[2:] if path.startswith("\\\\") else "\\\\?\\" + path
    return path


def fmt_size(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit == "bytes" else f"{n:,.1f} {unit}"
        n /= 1024
    return f"{n:,.1f} GB"


def scan(root: str) -> Scan:
    """Every folder and file under *root*, read-only."""
    result = Scan(root=root)
    top = long_path(root)
    started = time.time()
    count = 0
    for dirpath, dirnames, filenames in os.walk(top):
        rel_dir = os.path.relpath(dirpath, top).replace(os.sep, "/")
        rel_dir = "" if rel_dir == "." else rel_dir
        keep = []
        for name in sorted(dirnames):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if name.startswith(".") or name == "__pycache__":
                result.skipped_dirs.append(rel)
            else:
                keep.append(name)
                result.dirs.append(rel)
        dirnames[:] = keep
        for name in sorted(filenames):
            if name.lower() in SKIP_FILES or name.startswith("._"):
                continue
            rel = f"{rel_dir}/{name}" if rel_dir else name
            try:
                st = os.stat(os.path.join(dirpath, name))
            except OSError as err:
                result.problems.append(f"Could not read {rel}: {err}")
                continue
            result.files.append(FileInfo(rel=rel, size=st.st_size, mtime=st.st_mtime))
            count += 1
            if count % 20000 == 0:
                print(f"  looked at {count:,} files ({time.time() - started:.0f} s)…", flush=True)
    return result


def parts_of(rel: str) -> list[str]:
    return rel.split("/")


def is_capture_photo(info: FileInfo) -> bool:
    """A photo the camera took: not in _processed or a patches folder."""
    parts = parts_of(info.rel)
    ext = os.path.splitext(parts[-1])[1].lower()
    if ext not in PHOTO_EXTS:
        return False
    folders = [p.lower() for p in parts[:-1]]
    patch_folders = any(f in (PATCHES, "01_patches") or f.startswith("_crops") for f in folders)
    return PROCESSED not in parts[:-1] and not patch_folders


def detection_stem(name: str) -> str | None:
    if not name.lower().endswith(".json"):
        return None
    for marker in DETECTION_MARKERS:
        index = name.find(marker)
        if index > 0:
            return name[:index]
    return None


def in_backups(rel: str) -> bool:
    folders = parts_of(rel)[:-1]
    return BACKUPS in folders and PROCESSED in folders


def is_record_file(rel: str) -> bool:
    parts = parts_of(rel)
    return parts[-1] in RECORD_NAMES or (PROCESSED in parts[:-1] and any(p in RECORD_FOLDERS for p in parts[:-1]))


def owner_stem(name: str, stems: set[str]) -> str | None:
    """The photo stem *name* starts with (`<stem>_0_Mothbot….jpg`, `<stem>_botdetection.json`)."""
    for i in range(len(name) - 1, 0, -1):
        if name[i] in "_." and name[:i] in stems:
            return name[:i]
    return None


def mirror_folder(rel_dir: str) -> str:
    """`_processed/a/b` → `a/b`: where a result folder's photos sit in the project."""
    parts = [p for p in parts_of(rel_dir) if p != PROCESSED]
    if parts and parts[-1].lower() == PATCHES:
        parts = parts[:-1]
    return "/".join(parts)


def classify(
    scan_result: Scan, photos_per_folder: int, all_detections: bool, with_backups: bool, max_data_bytes: int, with_nobg: bool = False
) -> set[str]:
    """Labels each file and chooses what goes in the zip. Returns the kept photo stems."""
    files = scan_result.files
    stems: set[str] = set()
    photos_by_folder: dict[str, list[FileInfo]] = {}
    for info in files:
        name = parts_of(info.rel)[-1]
        if is_capture_photo(info):
            info.kind = "photo"
            stem = os.path.splitext(name)[0]
            info.owner = stem
            stems.add(stem)
            photos_by_folder.setdefault(os.path.dirname(info.rel), []).append(info)
        elif detection_stem(name):
            stems.add(detection_stem(name))  # results shared without their photos

    detections_by_folder: dict[str, list[FileInfo]] = {}
    has_patches: set[str] = set()
    for info in files:
        if info.kind == "photo":
            continue
        name = parts_of(info.rel)[-1]
        ext = os.path.splitext(name)[1].lower()
        owner = owner_stem(name, stems)
        if owner:
            info.owner = owner
            if ext in PHOTO_EXTS:
                info.kind = "derived-image"
                has_patches.add(owner)
            elif detection_stem(name):
                info.kind = "detection"
                detections_by_folder.setdefault(os.path.dirname(info.rel), []).append(info)
            else:
                info.kind = "data" if ext in DATA_EXTS else "other"
        elif ext in DATA_EXTS:
            info.kind = "data"

    def pick(candidates: list[str]) -> list[str]:
        unique = sorted(set(candidates))
        with_results = [s for s in unique if s in has_patches]
        chosen = with_results[:photos_per_folder]
        for s in unique:
            if len(chosen) >= photos_per_folder:
                break
            if s not in chosen:
                chosen.append(s)
        return chosen

    kept: set[str] = set()
    for folder in sorted(photos_by_folder):
        kept.update(pick([p.owner for p in photos_by_folder[folder] if p.owner]))
    # Result folders whose photos aren't here (a project shared without its photos).
    for folder in sorted(detections_by_folder):
        folder_stems = [d.owner for d in detections_by_folder[folder] if d.owner]
        if not any(s in kept for s in folder_stems) and mirror_folder(folder) not in photos_by_folder:
            kept.update(pick(folder_stems))

    for info in files:
        if in_backups(info.rel) and not with_backups:
            continue
        if info.kind == "derived-image" and info.rel.lower().endswith("_nobg.png") and not with_nobg:
            continue
        if info.kind in ("photo",):
            if info.owner in kept:
                info.action = "keep-photo"
        elif info.kind in ("derived-image", "detection") or (info.kind in ("data", "other") and info.owner):
            if info.owner in kept or (all_detections and info.kind in ("detection", "data")):
                info.action = "copied"
        elif info.kind == "data" and (is_record_file(info.rel) or info.size <= max_data_bytes):
            info.action = "copied"
    return kept


def jpeg_exif_segments(data: bytes) -> bytes:
    """The APP1 (EXIF/XMP) segments of a JPEG, to keep in its stand-in."""
    out = b""
    i = 2 if data[:2] == b"\xff\xd8" else len(data)
    while i + 4 <= len(data) and data[i] == 0xFF:
        marker = data[i + 1]
        if marker in (0xDA, 0xD9):  # start of scan / end of image
            break
        length = int.from_bytes(data[i + 2 : i + 4], "big")
        if marker == 0xE1:
            out += data[i : i + 2 + length]
        i += 2 + length
    return out


def kept_photo_bytes(path: str, ext: str, full_size: bool) -> tuple[bytes | None, str]:
    """(bytes, how) for a kept photo; None bytes means copy the file as it is."""
    if full_size:
        return None, "copied"
    if ext in JPEG_EXTS:
        try:
            from PIL import Image  # type: ignore

            with Image.open(path) as im:
                exif = im.info.get("exif")
                im.thumbnail((SHRUNK_SIZE, SHRUNK_SIZE))
                if im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=80, **({"exif": exif} if exif else {}))
                return buf.getvalue(), "shrunk"
        except ImportError:
            pass
        except Exception:
            pass  # unreadable by Pillow: fall back to the stand-in
        with open(path, "rb") as fh:
            head = fh.read(256 * 1024)
        return GREY_JPEG[:2] + jpeg_exif_segments(head) + GREY_JPEG[2:], "stand-in"
    if os.path.getsize(path) <= MAX_UNSHRUNK_PHOTO:
        return None, "copied"
    return b"", "stand-in"


def counts_line(c: dict[str, int], kept: int) -> str:
    bits = []
    if c.get("photo"):
        bits.append(f"{c['photo']:,} photos" + (f" (kept {kept})" if kept else ""))
    if c.get("detection"):
        bits.append(f"{c['detection']:,} detection files")
    if c.get("derived-image"):
        bits.append(f"{c['derived-image']:,} patch images")
    if c.get("data"):
        bits.append(f"{c['data']:,} data files")
    if c.get("other"):
        bits.append(f"{c['other']:,} other files")
    return " · ".join(bits)


def tree_text(project_name: str, scan_result: Scan) -> str:
    by_dir: dict[str, dict[str, int]] = {}
    kept_by_dir: dict[str, int] = {}
    for info in scan_result.files:
        folder = os.path.dirname(info.rel)
        by_dir.setdefault(folder, {}).setdefault(info.kind, 0)
        by_dir[folder][info.kind] += 1
        if info.action in ("shrunk", "stand-in", "copied") and info.kind == "photo":
            kept_by_dir[folder] = kept_by_dir.get(folder, 0) + 1
    lines = [f"{project_name}/    {counts_line(by_dir.get('', {}), kept_by_dir.get('', 0))}".rstrip()]
    for rel in sorted(scan_result.dirs, key=lambda r: r.lower()):
        depth = rel.count("/") + 1
        name = rel.rsplit("/", 1)[-1]
        summary = counts_line(by_dir.get(rel, {}), kept_by_dir.get(rel, 0))
        lines.append(f"{'    ' * depth}{name}/    {summary}".rstrip())
    for rel in scan_result.skipped_dirs:
        lines.append(f"(not looked into: {rel}/)")
    return "\n".join(lines) + "\n"


def listing_text(scan_result: Scan) -> str:
    rows = ["path\tsize\tmodified\tin_zip"]
    for info in scan_result.files:
        modified = datetime.fromtimestamp(info.mtime).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(f"{info.rel}\t{info.size}\t{modified}\t{info.action}")
    return "\n".join(rows) + "\n"


def inside(child: str, parent: str) -> bool:
    child, parent = os.path.realpath(child), os.path.realpath(parent)
    return child == parent or child.startswith(parent.rstrip(os.sep) + os.sep)


@dataclass
class MiniProjectResult:
    zip_path: str
    zip_bytes: int
    project_files: int
    project_bytes: int
    zipped_files: int
    photos_kept: int
    seconds: float
    problems: list[str]


def default_out_dir() -> str:
    """Downloads, where people look for a file to send; else the home folder."""
    downloads = os.path.join(os.path.expanduser("~"), "Downloads")
    return downloads if os.path.isdir(downloads) else os.path.expanduser("~")


def make_mini_project(
    project: str,
    out_dir: str,
    *,
    photos_per_folder: int = 1,
    full_size_photos: bool = False,
    all_detections: bool = False,
    with_backups: bool = False,
    max_data_mb: float = 5,
    with_nobg: bool = False,
) -> MiniProjectResult:
    """Writes the mini copy of *project* as a zip in *out_dir*, printing progress as it goes."""
    project = os.path.abspath(os.path.expanduser(project.strip().strip('"')))
    if not os.path.isdir(project):
        raise FileNotFoundError(f"Not a folder: {project}")
    project_name = os.path.basename(project.rstrip(os.sep)) or "project"

    out_dir = os.path.abspath(os.path.expanduser(out_dir))
    if inside(out_dir, project):
        out_dir = os.path.dirname(project.rstrip(os.sep))
        print(f"The zip can't go inside the project, so it goes next to it: {out_dir}")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    zip_path = os.path.join(out_dir, f"{project_name}-mini-{stamp}.zip")

    print(f"Looking through {project} (read-only)…", flush=True)
    started = time.time()
    found = scan(project)
    max_data_bytes = int(max_data_mb * 1024 * 1024)
    kept = classify(found, max(1, photos_per_folder), all_detections, with_backups, max_data_bytes, with_nobg)
    to_copy = [f for f in found.files if f.action != "listed"]
    print(
        f"  {len(found.files):,} files in {len(found.dirs):,} folders; "
        f"keeping {len(kept):,} photos and {len(to_copy) - sum(f.kind == 'photo' for f in to_copy):,} other files.",
        flush=True,
    )

    try:
        import PIL  # type: ignore  # noqa: F401

        has_pillow = True
    except ImportError:
        has_pillow = False

    partial = zip_path + ".partial"
    written = 0
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in found.dirs:
            zf.writestr(zipfile.ZipInfo(f"{project_name}/{rel}/"), b"")
        for n, info in enumerate(to_copy, 1):
            source = os.path.join(long_path(project), *parts_of(info.rel))
            arcname = f"{project_name}/{info.rel}"
            ext = os.path.splitext(info.rel)[1].lower()
            already_compressed = ext in PHOTO_EXTS or ext == ".parquet"
            try:
                if info.kind == "photo":
                    data, how = kept_photo_bytes(source, ext, full_size_photos)
                    info.action = how
                    if data is None:
                        zf.write(source, arcname, compress_type=zipfile.ZIP_STORED)
                    else:
                        zf.writestr(arcname, data, compress_type=zipfile.ZIP_STORED)
                else:
                    zf.write(source, arcname, compress_type=zipfile.ZIP_STORED if already_compressed else zipfile.ZIP_DEFLATED)
                written += 1
            except OSError as err:
                info.action = "listed"
                found.problems.append(f"Could not copy {info.rel}: {err}")
            if n % 500 == 0 or n == len(to_copy):
                print(f"  zipped {n:,} of {len(to_copy):,} files…", flush=True)

        photos_kept = [f for f in found.files if f.kind == "photo" and f.action != "listed"]
        how = {a: sum(f.action == a for f in photos_kept) for a in ("shrunk", "stand-in", "copied")}
        project_bytes = sum(f.size for f in found.files)
        readme = [
            f"Mini copy of {project}",
            f"Made {datetime.now():%Y-%m-%d %H:%M} by make_mini_project.py {VERSION}",
            f"Python {platform.python_version()} on {platform.system()} {platform.release()}; Pillow {'yes' if has_pillow else 'no'}",
            f"Options: photos per folder {photos_per_folder}, full-size photos {full_size_photos}, "
            f"all detections {all_detections}, backups {with_backups}, background-removed patches {with_nobg}",
            "",
            f"The real project: {len(found.files):,} files, {fmt_size(project_bytes)}, in {len(found.dirs):,} folders.",
            f"In this zip: {written:,} files. Photos kept: {how['shrunk']:,} shrunk, {how['stand-in']:,} grey stand-ins "
            f"with their EXIF, {how['copied']:,} as they are.",
            "",
            f"{project_name}/   the project's folders, with one photo per folder and all data files",
            "tree.txt      every folder and what it holds in the real project",
            "listing.tsv   every file in the real project (path, size, modified, what the zip has of it)",
        ]
        too_big = sorted(
            (
                f
                for f in found.files
                if f.kind == "data" and f.action == "listed" and f.size > max_data_bytes
                and (with_backups or not in_backups(f.rel))
            ),
            key=lambda f: -f.size,
        )
        if too_big:
            readme += ["", f"Data files left out for size (over {max_data_mb:g} MB; run with --max-data-mb to include):"]
            readme += [f"  {f.rel}  ({fmt_size(f.size)})" for f in too_big[:50]]
        if found.problems:
            readme += ["", "Problems:"] + [f"  {p}" for p in found.problems[:200]]
        zf.writestr("MINI-PROJECT-README.txt", "\n".join(readme) + "\n")
        zf.writestr("tree.txt", tree_text(project_name, found))
        zf.writestr("listing.tsv", listing_text(found))

    os.replace(partial, zip_path)
    return MiniProjectResult(
        zip_path=zip_path,
        zip_bytes=os.path.getsize(zip_path),
        project_files=len(found.files),
        project_bytes=project_bytes,
        zipped_files=written,
        photos_kept=len(photos_kept),
        seconds=time.time() - started,
        problems=found.problems,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Make a mini copy of a Mothbox project for debugging.")
    parser.add_argument("project", help="the project folder (or a folder of projects)")
    parser.add_argument("--photos-per-folder", type=int, default=1)
    parser.add_argument("--full-size-photos", action="store_true")
    parser.add_argument("--all-detections", action="store_true")
    parser.add_argument("--with-backups", action="store_true")
    parser.add_argument("--max-data-mb", type=float, default=5)
    parser.add_argument("--with-nobg", action="store_true")
    parser.add_argument("--out", help="folder to write the zip in (default: the current folder)")
    args = parser.parse_args(argv)

    try:
        result = make_mini_project(
            args.project,
            args.out or os.getcwd(),
            photos_per_folder=args.photos_per_folder,
            full_size_photos=args.full_size_photos,
            all_detections=args.all_detections,
            with_backups=args.with_backups,
            max_data_mb=args.max_data_mb,
            with_nobg=args.with_nobg,
        )
    except FileNotFoundError as err:
        print(err)
        return 1
    print()
    print(f"Done in {result.seconds:.0f} s. Send this file:")
    print(f"  {result.zip_path}  ({fmt_size(result.zip_bytes)})")
    if result.problems:
        print(f"  ({len(result.problems)} files couldn't be read; they're listed in MINI-PROJECT-README.txt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
