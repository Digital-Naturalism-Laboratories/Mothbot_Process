"""Session folders: which photo folders hold a project's captures.

The rule (agreed 2026-12-03; Classify's plan-session-folders.md and CONTEXT.md):

1. A **session folder** is the deepest folder whose name ends in a date (``2026-08-11``
   alone, or after ``_`` or ``-``): no session folder sits inside it. Its captures
   are the photos directly inside it.
2. A **deployment** is the folder directly holding session folders. Folders above it
   only organise.
3. A session folder directly in the project is its own deployment.
4. Everything else is left out: photos not directly in a session folder, and anything
   inside a session folder (reference photos, notes).
5. A folder can be **marked by hand** as a session folder, or as not one. Marks live in
   ``<project>/_processed/session-folders.json`` so they travel with the project, and
   Classify reads the same file. A mark overrides rules 1 and 4 for that folder.

Before the rule, Process took every folder holding photos. A project processed then,
with no marks file yet, keeps its undated folders that already have results: the scan
marks them (``first_run_marks``), and until it does, they count as marked.

Mothbot Classify has the same function (``session-folders.ts``); keep the two in step.
"""

import json
import os
import re
from dataclasses import dataclass, field

PROCESSED = "_processed"
MARKS_FILE = "session-folders.json"
MARKS_FORMAT = "mothbox-session-folders"
MARKS_VERSION = 1

SESSION = "session"
MARKED_SESSION = "marked_session"
UNDATED = "undated"
INSIDE_SESSION = "inside_session"
HOLDS_SESSIONS = "holds_sessions"
MARKED_NOT_SESSION = "marked_not_session"
SESSION_KINDS = frozenset({SESSION, MARKED_SESSION})

_DATE_AT_END = re.compile(r"(?:^|[_-])\d{4}-\d{2}-\d{2}$")


def ends_in_date(name):
    """True for ``2026-08-11``, ``superDorada_2026-08-11`` or ``night-2026-08-11``."""
    return bool(_DATE_AT_END.search((name or "").strip()))


# ──────────────────────────────────────────────────────────────
#  Relative paths ("" is the project folder itself)
# ──────────────────────────────────────────────────────────────

def norm_rel(rel):
    rel = str(rel or "").replace("\\", "/").strip("/")
    return "" if rel == "." else rel


def _parent(rel):
    return rel.rsplit("/", 1)[0] if "/" in rel else ""


def _ancestors(rel):
    """The folders above *rel* inside the project, nearest first, ending with ""."""
    while rel:
        rel = _parent(rel)
        yield rel


def _depth(rel):
    return rel.count("/") + 1 if rel else 0


def rel_in_project(project, folder):
    return norm_rel(os.path.relpath(os.path.abspath(folder), os.path.abspath(project)))


def deployment_of(session_rel):
    """Rule 2 and 3: the session folder's parent, or the session folder itself when it
    sits directly in the project."""
    session_rel = norm_rel(session_rel)
    return _parent(session_rel) if "/" in session_rel else session_rel


# ──────────────────────────────────────────────────────────────
#  Marks
# ──────────────────────────────────────────────────────────────

@dataclass
class Marks:
    sessions: set = field(default_factory=set)
    not_sessions: set = field(default_factory=set)
    exists: bool = False  # False: no marks file yet (the rule has never been applied here)


def marks_path(project):
    return os.path.join(os.path.abspath(project), PROCESSED, MARKS_FILE)


def _rel_list(value):
    if not isinstance(value, list):
        return set()
    return {norm_rel(v) for v in value if isinstance(v, str)}


def read_marks(project):
    try:
        with open(marks_path(project), "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return Marks()
    except (OSError, ValueError):
        # Unreadable: behave as marked-nothing, but don't treat it as a first run
        # (that would add marks on top of a file someone wrote by hand).
        return Marks(exists=True)
    if not isinstance(data, dict):
        return Marks(exists=True)
    return Marks(_rel_list(data.get("sessionFolders")), _rel_list(data.get("notSessionFolders")), True)


def write_marks(project, marks):
    """Writes the marks file. A project without ``_processed`` gets one, with its
    project marker, as Process does when it writes a project's first results."""
    project = os.path.abspath(project)
    if not os.path.isdir(os.path.join(project, PROCESSED)):
        from core.projects import write_marker
        write_marker(project)
    data = {
        "format": MARKS_FORMAT,
        "version": MARKS_VERSION,
        "sessionFolders": sorted(r or "." for r in marks.sessions),
        "notSessionFolders": sorted(r or "." for r in marks.not_sessions),
    }
    path = marks_path(project)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)
    marks.exists = True
    return marks


def missing_marks(project, marks=None):
    """Marks whose folder isn't there any more (renamed or moved without Process):
    ``[(rel, "session" | "not_session")]``."""
    marks = marks if marks is not None else read_marks(project)
    project = os.path.abspath(project)
    out = []
    for rels, mark in ((marks.sessions, "session"), (marks.not_sessions, "not_session")):
        for rel in sorted(rels):
            if not os.path.isdir(os.path.join(project, *[p for p in rel.split("/") if p])):
                out.append((rel, mark))
    return out


def set_mark(project, rel, mark):
    """Marks the folder at *rel* (inside *project*) ``"session"`` or ``"not_session"``,
    or removes its mark (``None``)."""
    if mark not in ("session", "not_session", None):
        raise ValueError(f"Unknown mark {mark!r}")
    rel = norm_rel(rel)
    marks = read_marks(project)
    marks.sessions.discard(rel)
    marks.not_sessions.discard(rel)
    if mark == "session":
        marks.sessions.add(rel)
    elif mark == "not_session":
        marks.not_sessions.add(rel)
    return write_marks(project, marks)


# ──────────────────────────────────────────────────────────────
#  The rule
# ──────────────────────────────────────────────────────────────

@dataclass
class FolderKind:
    kind: str
    session: str = None  # inside_session: the session folder it's in
    deployment: str = None  # session kinds: the deployment folder (rules 2 and 3)

    @property
    def is_session(self):
        return self.kind in SESSION_KINDS

    def reason(self):
        """Why the folder's photos are left out (or how it became a session)."""
        if self.kind == UNDATED:
            return "no date at the end of the folder name"
        if self.kind == INSIDE_SESSION:
            return f"inside the session folder {self.session.rsplit('/', 1)[-1] or 'above'}"
        if self.kind == HOLDS_SESSIONS:
            return "holds session folders, so photos directly in it aren't in a session"
        if self.kind == MARKED_NOT_SESSION:
            return "marked by hand: not a session"
        if self.kind == MARKED_SESSION:
            return "marked by hand as a session folder"
        return ""


def classify_folders(folder_rels, marks=None, project_name=""):
    """``{rel: FolderKind}`` for every folder in *folder_rels* (the project's folders
    that hold photos, or detection files; ``""`` is the project folder itself).

    *project_name* is the project folder's own name, used when the project folder
    itself holds photos.
    """
    marks = marks or Marks()
    folders = {norm_rel(r) for r in folder_rels}
    kinds = {}
    sessions = set()
    has_session_below = set()

    def name_of(rel):
        return rel.rsplit("/", 1)[-1] if rel else project_name

    def add_session(rel):
        sessions.add(rel)
        has_session_below.update(_ancestors(rel))

    # 1. Marks win for the folder they name (rule 5).
    for rel in folders:
        if rel in marks.not_sessions:
            kinds[rel] = FolderKind(MARKED_NOT_SESSION)
        elif rel in marks.sessions:
            kinds[rel] = FolderKind(MARKED_SESSION)
            add_session(rel)
    # 2. Anything inside a folder marked as a session is left out with it.
    for rel in folders - kinds.keys():
        above = next((a for a in _ancestors(rel) if a in marks.sessions), None)
        if above is not None:
            kinds[rel] = FolderKind(INSIDE_SESSION, session=above)
    # 3. Dated folders, deepest first: a session unless a session sits inside it.
    for rel in sorted(folders - kinds.keys(), key=_depth, reverse=True):
        if not ends_in_date(name_of(rel)):
            continue
        if rel in has_session_below:
            kinds[rel] = FolderKind(HOLDS_SESSIONS)
        else:
            kinds[rel] = FolderKind(SESSION)
            add_session(rel)
    # 4. Undated folders: inside a session, holding sessions, or just undated.
    for rel in folders - kinds.keys():
        above = None
        for a in _ancestors(rel):
            if a in sessions:
                above = a
                break
            # A dated folder without photos of its own is still the deepest dated
            # folder here: its sub-folders are inside it.
            if (a not in folders and a not in marks.not_sessions and a not in has_session_below
                    and ends_in_date(name_of(a))):
                above = a
                break
        if above is not None:
            kinds[rel] = FolderKind(INSIDE_SESSION, session=above)
        elif rel in has_session_below:
            kinds[rel] = FolderKind(HOLDS_SESSIONS)
        else:
            kinds[rel] = FolderKind(UNDATED)

    for rel, kind in kinds.items():
        if kind.is_session:
            kind.deployment = deployment_of(rel)
    return kinds


# ──────────────────────────────────────────────────────────────
#  On disk
# ──────────────────────────────────────────────────────────────

def _is_photo(name):
    return name.lower().endswith(".jpg")


def _skip_dir(name):
    return name == PROCESSED or name.lower() == "patches"


def find_photo_folders(root):
    """Every folder at or under *root* holding a photo, skipping ``_processed`` and
    ``patches`` folders (as the scan always has)."""
    found = []
    for folder, dirs, files in os.walk(os.path.abspath(root)):
        dirs[:] = sorted(d for d in dirs if not _skip_dir(d))
        if any(_is_photo(f) for f in files):
            found.append(os.path.abspath(folder))
    return sorted(found)


def _holds_photos(folder):
    try:
        return any(e.is_file() and _is_photo(e.name) for e in os.scandir(folder))
    except OSError:
        return False


def direct_photos(folder):
    try:
        return sorted(os.path.join(folder, e.name) for e in os.scandir(folder) if e.is_file() and _is_photo(e.name))
    except OSError:
        return []


def has_results(project, rel):
    """True if the folder at *rel* already has detection results in the project's
    ``_processed`` (read-only: never creates the mirror folder)."""
    from core.deployments import processed_rel_for
    try:
        processed_rel = processed_rel_for(project, rel) if rel else rel
    except Exception:  # noqa: BLE001 - an unreadable link file shouldn't hide results
        processed_rel = rel
    mirror = os.path.join(os.path.abspath(project), PROCESSED, *[p for p in norm_rel(processed_rel).split("/") if p])
    try:
        return any(e.name.endswith(("_botdetection.json", "_humandetection.json")) for e in os.scandir(mirror))
    except OSError:
        return False


def effective_marks(project, folder_rels, marks=None):
    """*marks*, plus (when the project has no marks file yet) the undated folders that
    already have results: processed before the rule, so they stay sessions."""
    marks = marks if marks is not None else read_marks(project)
    if marks.exists:
        return marks, set()
    kinds = classify_folders(folder_rels, marks, os.path.basename(os.path.abspath(project)))
    kept = {rel for rel, k in kinds.items() if k.kind == UNDATED and has_results(project, rel)}
    if not kept:
        return marks, set()
    return Marks(marks.sessions | kept, set(marks.not_sessions), False), kept


def first_run_marks(project, folder_rels):
    """The first scan with the rule: write the undated folders that already have
    results into the marks file, so nothing processed disappears. Returns them."""
    marks, kept = effective_marks(project, folder_rels)
    if kept:
        write_marks(project, marks)
    return kept


def classify_project(project, folders, marks=None):
    """``{absolute folder: FolderKind}`` for *folders* (absolute paths inside *project*).

    Folders between *project* and the given ones that hold photos themselves are
    taken into account (a folder inside a session is left out even when only it was
    scanned), but only the given folders are returned.
    """
    project = os.path.abspath(project)
    rel_of = {os.path.abspath(f): rel_in_project(project, f) for f in folders}
    rels = set(rel_of.values())
    for rel in list(rels):
        for a in _ancestors(rel):
            if a not in rels and _holds_photos(os.path.join(project, *[p for p in a.split("/") if p])):
                rels.add(a)
    marks, _kept = effective_marks(project, rels, marks)
    kinds = classify_folders(rels, marks, os.path.basename(project))
    return {folder: kinds[rel] for folder, rel in rel_of.items()}


def _inside(path, folder):
    try:
        return os.path.commonpath([os.path.abspath(path), os.path.abspath(folder)]) == os.path.abspath(folder)
    except ValueError:
        return False


def session_images(path, project_root=None):
    """The photos to process for *path*: the photos directly inside every session
    folder at or under it, sorted. This replaces listing every photo under *path*
    (``find_images_recursive``), which also took reference photos inside a session
    and stray photos beside session folders.

    *project_root* is the project *path* belongs to (the stages' dataset root); without
    it, or when *path* isn't inside it, the nearest project above *path* is used.
    Results without photos (a path inside ``_processed``) are listed as before.
    """
    path = os.path.abspath(path)
    if PROCESSED in path.split(os.sep):
        from core.common import find_images_recursive
        return find_images_recursive(path)
    project = os.path.abspath(project_root) if project_root else None
    if not project or not _inside(path, project):
        from core.projects import project_root_for
        project = project_root_for(path) or path
    kinds = classify_project(project, find_photo_folders(path))
    images = []
    for folder, kind in sorted(kinds.items()):
        if kind.is_session:
            images.extend(direct_photos(folder))
    return images
