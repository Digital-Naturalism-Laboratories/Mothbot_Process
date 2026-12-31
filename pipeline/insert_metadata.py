#!/usr/bin/env python3

"""
MOTHBOT_InsertMetadata
This script tries to put field sheet metadata into the json files associated with each raw image

Get list of taxa from just specific region in GBIF
ex:
country = 'PA' #2 letter country code https://en.wikipedia.org/wiki/ISO_3166-1_alpha-2 "Panama"==PA
classKey = '216' # just insects i think

Example search in GBIF
https://www.gbif.org/occurrence/taxonomy?country=PA&taxon_key=212


Arguments:
  -h, --help    Show this help message and exit

"""

# import polars as pl
import os
import sys
import json
from core.device_info import device_from_exif, device_type_id_for, standard_device_type
import argparse
import re
import numpy as np
from PIL import Image
from PIL import ImageFile

from datetime import datetime, timedelta
from collections import defaultdict
import csv

from core.common import (
    find_date_folders,
    find_images_recursive,
    find_detection_matches,
    find_detection_matches_processed,
    update_main_list,
    current_timestamp,
    get_rotated_rect_raw_coordinates,
)

ImageFile.LOAD_TRUNCATED_IMAGES = (
    True  # makes ok for use images that are messed up slightly
)

# ~~~~Variables to Change~~~~~~~

INPUT_PATH = r"G:\Shared drives\Mothbox Management\Testing\ExampleDataset\Les_BeachPalm_hopeCobo_2025-06-20"  # raw string

METADATA_PATH = r"..\Mothbox_Main_Metadata_Field_Sheet_Example - Form responses 1.csv"
# UTC_OFFSET= 8 # The file shou Panama is -5, Indonesia is 8 change for different locations

TAXA_LIST_PATH = r"..\SpeciesList_CountryIndonesia_TaxaInsecta.csv"  # downloaded from GBIF for example just insects in panama: https://www.gbif.org/occurrence/taxonomy?country=PA&taxon_key=216


# you probably always want these below as true
ID_HUMANDETECTIONS = True
ID_BOTDETECTIONS = True

# ~~~~Flexible Field Sheet Support~~~~~~~
#
# Different scientists customize their field sheets (extra columns like
# "timelapse_interval", multiple attractors, "country" instead of "dataset",
# etc.). Two things make that flexible instead of breaking the script:
#
# 1) Every column that exists in a field sheet's CSV gets copied onto the
#    output JSON automatically (see "field_sheet_metadata" in
#    load_anylabeling_data below), under whatever name the scientist used
#    for it. New/unexpected columns are never dropped.
#
# 2) A handful of "canonical" fields are ALSO copied to fixed keys
#    (data["device"], data["latitude"], etc.) because other scripts in this
#    pipeline (e.g. export_csv.py) expect those exact keys to exist on every
#    sample. FIELD_ALIASES lets a canonical field be filled in from whichever
#    of several possible column names a given sheet actually used. If you
#    see a field sheet that calls something by yet another name, just add it
#    to the list here -- no other code needs to change.
#
# Column name matching is case/whitespace-insensitive and treats spaces the
# same as underscores (e.g. "Deploy Date", "deploy_date", and "DEPLOY_DATE"
# are all treated as the same column).
FIELD_ALIASES = {
    "device": ["device"],
    "device_name": ["device_name"],
    "firmware": ["firmware"],
    "sheet": ["sheet"],
    "dataset": ["dataset"],
    "project": ["project"],
    "site": ["site"],
    "latitude": ["latitude"],
    "longitude": ["longitude"],
    "height_above_ground": ["height_above_ground"],
    "deployment_name": ["deployment_name"],
    "UTC": ["UTC"],
    "deployment_date": ["deployment_date", "deploy_date"],
    "collect_date": ["collect_date"],
    "data_storage_location": ["data_storage_location"],
    "crew": ["crew"],
    "notes": ["notes"],
    "schedule": ["schedule"],
    "habitat": ["habitat"],
    # Sheets supporting multiple attractors use attractor1/2/3 instead of a
    # single "attractor" column. Fall back to attractor1 so the legacy
    # "attractor" field (used by export_csv.py) still gets a sensible value;
    # attractor1/2/3 and their *_settings columns are also preserved in full
    # via field_sheet_metadata regardless of this fallback.
    "attractor": ["attractor", "attractor1"],
    "attractor_location": ["attractor_location"],
    # Ontology fields (Automated Insect Monitoring Ontology: Device, Location, Site, Target, Sensor).
    "device_type": ["device_type", "devicetype", "mothbox_type", "device_model"],
    "facing_direction": ["facing_direction", "facing", "heading"],
    "site_description": ["site_description", "site_notes"],
    "land_use_type": ["land_use_type", "land_use", "landuse"],
    "target_type": ["target_type", "target_material"],
    "target_width_cm": ["target_width_cm", "target_width"],
    "target_height_cm": ["target_height_cm", "target_height"],
    "target_distance_cm": ["target_distance_cm", "target_distance"],
    "sensor_type": ["sensor_type", "sensor"],
    "sensor_resolution": ["sensor_resolution", "camera_resolution", "resolution"],
}

# Field sheets describe up to this many attractors: attractor1, attractor1_location,
# attractor1_power (watts), attractor1_settings (free text), attractor2, ...
MAX_ATTRACTORS = 5


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_path",
        required=False,
        default=INPUT_PATH,
        help="path to images for classification (ex: datasets/test_images/data)",
    )

    parser.add_argument(
        "--ID_Hum",
        required=False,
        default=ID_HUMANDETECTIONS,
        help="ID detections made by humans?",
    )
    parser.add_argument(
        "--ID_Bot",
        required=False,
        default=ID_BOTDETECTIONS,
        help="ID detections made by robots?",
    )
    parser.add_argument(
        "--metadata",
        required=False,
        default=METADATA_PATH,
        help="path to csv of field metadata",
    )

    return parser.parse_args()


# FUNCTIONS ~~~~~~~~~~~~~


def extract_number(raw_height):
    """
    Extracts the numerical value from a string representing height.

    Args:
      raw_height: The string containing the height information.

    Returns:
      The numerical value of the height as a float, or None if no numerical value
      could be extracted.
    """
    if not raw_height:
        return None
    # Use regular expression to find the first floating-point or integer number
    match = re.search(r"[-+]?\d+\.?\d*|\d+", str(raw_height))
    if match:
        return float(match.group(0))
    else:
        return None


def handle_rotation_annotation(points):
    """Converts an oriented bounding box to a horizontal bounding box.

    Args:
      points: A list of points representing the vertices of the oriented bounding box.

    Returns:
      A tuple containing the top, left, width, and height of the horizontal bounding box.
    """

    min_x = float("inf")
    max_x = -float("inf")
    min_y = float("inf")
    max_y = -float("inf")

    for point in points:
        x, y = point
        min_x = min(min_x, x)
        max_x = max(max_x, x)
        min_y = min(min_y, y)
        max_y = max(max_y, y)

    top = min_y
    left = min_x
    width = max_x - min_x
    height = max_y - min_y

    return top, left, width, height


# PUt everything in the JSON


def get_aliased(metadata, canonical_name, default=""):
    """Look up a canonical field's value in a (normalized) metadata row,
    trying each of its known aliases (see FIELD_ALIASES) in order and
    returning the first one that's actually present and non-empty.

    `metadata` is expected to already have normalized (lowercase,
    whitespace/space-vs-underscore insensitive) keys -- see _normalize_row.
    """
    for alias in FIELD_ALIASES.get(canonical_name, [canonical_name]):
        key = _normalize_key(alias)
        value = metadata.get(key)
        if value not in (None, ""):
            return value
    return default


def _number_or_none(value):
    number = extract_number(value) if value not in (None, "") else None
    return number


def attractors_from_metadata(metadata):
    """The deployment's attractors as a list (ontology: Attractor), from the field sheet's
    ``attractor`` / ``attractorN`` columns and their ``_location``, ``_power`` and
    ``_settings`` columns. Each entry has camelCase keys, as decided for files."""
    attractors = []
    prefixes = ["attractor"] + [f"attractor{n}" for n in range(1, MAX_ATTRACTORS + 1)]
    seen_types = set()
    for prefix in prefixes:
        kind = metadata.get(_normalize_key(prefix))
        if kind in (None, ""):
            continue
        location = metadata.get(_normalize_key(f"{prefix}_location"))
        if prefix == "attractor1" and location in (None, ""):
            location = metadata.get(_normalize_key("attractor_location"))
        power = _number_or_none(metadata.get(_normalize_key(f"{prefix}_power")) or metadata.get(_normalize_key(f"{prefix}_power_w")))
        settings = metadata.get(_normalize_key(f"{prefix}_settings"))
        key = (str(kind), str(location or ""))
        # "attractor" and "attractor1" often repeat each other on older sheets.
        if key in seen_types:
            continue
        seen_types.add(key)
        entry = {"attractorType": str(kind)}
        if location not in (None, ""):
            entry["attractorLocation"] = str(location)
        if power is not None:
            entry["powerW"] = power
        if settings not in (None, ""):
            entry["settings"] = str(settings)
        attractors.append(entry)
    return attractors


def ontology_fields_from_metadata(metadata, exif_device=None, device_choice=None):
    """Device, site, location, target and sensor fields named as in the ontology (camelCase).

    Which device type, in order: the one chosen in Process (``device_choice``, a full device
    description), the field sheet's ``device_type``, then what the photo's EXIF says (the
    device chosen in the Mothbox settings editor, else the board). The full description goes
    into ``deviceTypeDefinition`` whenever it is known.
    """
    exif_device = exif_device or {}
    definition = device_choice or None
    sheet_type = get_aliased(metadata, "device_type")
    if definition is None and sheet_type:
        definition = standard_device_type(device_type_id_for(sheet_type) or "")
    if definition is None and not sheet_type:
        definition = exif_device.get("deviceDefinition") or standard_device_type(
            exif_device.get("deviceTypeID") or device_type_id_for(exif_device.get("deviceType")) or "")
    if definition:
        device_type = definition.get("deviceType", "")
        device_type_id = definition.get("deviceTypeID", "")
    else:
        device_type = sheet_type or exif_device.get("deviceType", "")
        device_type_id = device_type_id_for(device_type) or exif_device.get("deviceTypeID", "")
    fields = {
        "deviceID": get_aliased(metadata, "device") or exif_device.get("device", ""),
        "deviceType": device_type,
        "deviceTypeID": device_type_id or "",
        "firmwareVersion": str(get_aliased(metadata, "firmware") or exif_device.get("firmware", "")),
        "siteName": get_aliased(metadata, "site"),
        "siteDescription": get_aliased(metadata, "site_description"),
        "landUseType": get_aliased(metadata, "land_use_type"),
        "facingDirection": get_aliased(metadata, "facing_direction"),
        "attractors": attractors_from_metadata(metadata),
        "target": {
            "targetType": get_aliased(metadata, "target_type") or get_aliased(metadata, "sheet"),
            "targetWidthCm": _number_or_none(get_aliased(metadata, "target_width_cm")),
            "targetHeightCm": _number_or_none(get_aliased(metadata, "target_height_cm")),
            "targetDistanceCm": _number_or_none(get_aliased(metadata, "target_distance_cm")),
        },
        "sensor": {
            "sensorType": get_aliased(metadata, "sensor_type") or "camera",
            "sensorResolution": get_aliased(metadata, "sensor_resolution"),
        },
    }
    if definition:
        fields["deviceTypeDefinition"] = definition
    return fields


def load_anylabeling_data(json_path, image_path, metadata, overwrite=True, device_choice=None):
    """Writes field-sheet metadata into an AnyLabeling-style detection JSON.

    `metadata` is one normalized row from the field sheet CSV (see
    _normalize_row/find_csv_match) -- a dict that may contain any columns a
    given scientist's sheet happens to have, not just the ones this script
    knows about.

    Two things happen here so the script stays flexible:
      1. A fixed set of "well known" fields get copied onto flat keys
         (data["device"], data["latitude"], ...) using FIELD_ALIASES to
         tolerate sheets that name them slightly differently. Other scripts
         in this pipeline (export_csv.py) depend on these exact keys
         existing, so they're always written, defaulting to "" / "0.00000"
         etc. when a sheet doesn't have that column at all.
      2. EVERY column actually present in the sheet -- known or not (e.g.
         timelapse_interval, attractor2, attractor3, attractor1_settings,
         target_material, nearby_vegetation, country, device_name...) -- is
         also written wholesale into data["field_sheet_metadata"], so
         nothing a scientist adds to their sheet is ever silently dropped,
         even if no other part of the pipeline knows what to do with it yet.
    """
    therawgroundheight = get_aliased(metadata, "height_above_ground", "-1")

    with open(json_path, "r") as f:
        data = json.load(f)

    if not overwrite and data.get("field_sheet_metadata"):
        print(f"Skipping (metadata already present, overwrite=False): {json_path}")
        return

    # The firmware writes the device name, firmware and body model into each photo's
    # EXIF; use them when the field sheet leaves them out.
    needs_exif = (not get_aliased(metadata, "device") or not get_aliased(metadata, "firmware")
                  or (not get_aliased(metadata, "device_type") and not device_choice))
    exif_device = device_from_exif(image_path) if needs_exif else {}

    data["filepath"] = image_path
    data["uploaded"] = metadata.get("uploaded", "")
    data["sd"] = metadata.get("sd_card", "")
    data["device"] = get_aliased(metadata, "device") or exif_device.get("device", "")
    data["firmware"] = str(get_aliased(metadata, "firmware") or exif_device.get("firmware", ""))
    data["sheet"] = get_aliased(metadata, "sheet")
    data["datasetcollection"] = get_aliased(metadata, "dataset")
    data["project"] = get_aliased(metadata, "project")
    data["site"] = get_aliased(metadata, "site")
    data["longitude"] = get_aliased(metadata, "longitude", "0.00000")
    data["latitude"] = get_aliased(metadata, "latitude", "0.00000")
    data["ground_height"] = extract_number(therawgroundheight)
    data["deployment_name"] = get_aliased(metadata, "deployment_name")
    data["UTC"] = get_aliased(metadata, "UTC", "0")
    data["deployment_date"] = get_aliased(metadata, "deployment_date")
    data["collect_date"] = get_aliased(metadata, "collect_date")
    data["data_storage_location"] = get_aliased(metadata, "data_storage_location")
    data["crew"] = get_aliased(metadata, "crew")
    data["notes"] = get_aliased(metadata, "notes")
    data["schedule"] = get_aliased(metadata, "schedule")
    data["habitat"] = get_aliased(metadata, "habitat")
    data["attractor"] = get_aliased(metadata, "attractor")
    data["attractor_location"] = get_aliased(metadata, "attractor_location")
    # The same deployment described with the ontology's names (camelCase, as decided for
    # files); the older keys above stay for the tools that read them.
    data.update(ontology_fields_from_metadata(metadata, exif_device, device_choice))

    # Flexible passthrough: keep every column from the field sheet,
    # whatever it's called, so extra/custom info is never lost.
    data["field_sheet_metadata"] = dict(metadata)

    with open(json_path, "w") as f:
        json.dump(data, f, indent=4)

    print("Metadata written into 'Json' field for." + str(json_path))

    return


# Maybe this?
def connect_metadata_matched_img_json_pairs(
    hu_matched_img_json_pairs, bot_matched_img_json_pairs, metadata, overwrite=True, device_choice=None
):

    # Process Human Detections
    print("processing Human Detections.........")
    if ID_HUMANDETECTIONS:
        # Next process each pair and generate temporary files for the ROI of each detection in each image
        # Iterate through image-JSON pairs
        index = 0
        numofpairs = len(hu_matched_img_json_pairs)
        for pair in hu_matched_img_json_pairs:

            # Load JSON file
            image_path, json_path = pair[:2]  # Always extract the first two elements

            load_anylabeling_data(json_path, image_path, metadata, overwrite=overwrite, device_choice=device_choice)

    print("processing BOT Detections.........")
    if ID_BOTDETECTIONS:
        # Next process each pair and generate temporary files for the ROI of each detection in each image
        # Iterate through image-JSON pairs
        index = 0
        numofpairs = len(bot_matched_img_json_pairs)
        for pair in bot_matched_img_json_pairs:
            # Load JSON file and
            image_path, json_path = pair[:2]  # Always extract the first two elements

            load_anylabeling_data(json_path, image_path, metadata, overwrite=overwrite, device_choice=device_choice)


def _normalize_key(key: str) -> str:
    """Normalize a CSV column header so field sheets with different
    capitalization or spacing for the same field (e.g. 'Deploy Date',
    'deploy_date', 'DEPLOY_DATE') are all treated as the same column.
    """
    if key is None:
        return key
    return key.strip().lower().replace(" ", "_")


def _normalize_row(row: dict) -> dict:
    """Returns a copy of a csv.DictReader row with normalized keys (see
    _normalize_key) and whitespace-stripped string values. This is what
    lets the rest of the script -- and any extra/custom columns a
    scientist's sheet happens to have -- be looked up reliably regardless
    of exactly how the sheet's headers were typed.
    """
    normalized = {}
    for key, value in row.items():
        if key is None:
            # csv.DictReader puts any "extra" unnamed columns under the
            # None key as a list; there's nothing meaningful to normalize.
            continue
        norm_key = _normalize_key(key)
        norm_value = value.strip() if isinstance(value, str) else value
        normalized[norm_key] = norm_value
    return normalized


def _without_first_prefix(name: str) -> str:
    """Return the string with the first underscore-separated prefix removed.
    e.g. 'Indonesia_Les_Wilan...' -> 'Les_Wilan...'. If no underscore, returns original.
    """
    if not name:
        return name
    parts = name.split("_", 1)
    return parts[1] if len(parts) == 2 else name


_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _prefix_variants(name: str, max_strips: int = 4) -> set:
    """Return a set of lowercase variants of *name* produced by repeatedly
    stripping the first underscore-delimited prefix segment.

    Pure date strings (YYYY-MM-DD) are excluded — they are too generic to
    match on safely when multiple deployments share the same date.

    e.g. 'MarburgBioBlitz_bigpole_TalkApe_2026-06-01' →
         {'marburgbioblitz_bigpole_talkape_2026-06-01',
          'bigpole_talkape_2026-06-01',
          'talkape_2026-06-01'}
         (bare '2026-06-01' is excluded)
    """
    variants = set()
    current = name
    for _ in range(max_strips + 1):
        low = current.lower()
        if not _DATE_ONLY_RE.match(low):
            variants.add(low)
        stripped = _without_first_prefix(current)
        if stripped == current:
            break
        current = stripped
    return variants


_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_NIGHT_DATE_RE = re.compile(r"(?:^|[_-])(\d{4}-\d{2}-\d{2})$")


def _night_date(folder_name: str):
    """The date a night folder's name ends in (``liftPanga_2026-10-30``), or None."""
    match = _NIGHT_DATE_RE.search((folder_name or "").strip())
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y-%m-%d").date()
    except ValueError:
        return None


def _possible_dates(text: str) -> dict:
    """The dates a field-sheet cell can mean, by how it is read: ``iso``, or ``mdy`` and
    ``dmy`` for ``10/27/2026`` / ``27.10.2026`` (Google Sheets writes its owner's order)."""
    text = (text or "").strip()
    match = _ISO_DATE_RE.search(text)
    if match:
        try:
            return {"iso": datetime.strptime(match.group(0), "%Y-%m-%d").date()}
        except ValueError:
            return {}
    match = re.match(r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})", text)
    if not match:
        return {}
    first, second, year = (int(part) for part in match.groups())
    dates = {}
    for order, month, day in (("mdy", first, second), ("dmy", second, first)):
        try:
            dates[order] = datetime(year, month, day).date()
        except ValueError:
            pass
    return dates


def deployment_dates(row: dict):
    """``(deploy, collect)`` dates of a field-sheet row; either is None when it can't be read.

    The deploy date comes from the end of the deployment name, else the deploy column.
    Comparing the two also shows whether the sheet writes month or day first.
    """
    named = _night_date(row.get("deployment_name") or "")
    column = _possible_dates(get_aliased(row, "deployment_date"))
    deploy = named or column.get("iso") or column.get("mdy") or column.get("dmy")
    order = next((o for o, date in column.items() if o != "iso" and date == deploy), None)

    collect = _possible_dates(get_aliased(row, "collect_date"))
    if "iso" in collect:
        return deploy, collect["iso"]
    readings = [collect[order]] if order in collect and len(set(column.values())) > 1 else list(collect.values())
    # A box is collected on or after the day it was put out.
    readings = [date for date in readings if deploy is None or date >= deploy]
    return deploy, min(readings) if readings else None


def _plain(text: str) -> str:
    """Letters and digits only, lower case: "Juan Grande stream" and "JuanGrandestream" agree."""
    return re.sub(r"[^a-z0-9]", "", (text or "").lower())


def _read_field_sheet(metadata_path: str) -> list:
    """The field sheet's rows, with normalized column names.

    Forms that were edited can end up with two columns of the same name (``attractor2``
    twice). csv.DictReader keeps only the last, even when it is blank, so for each name
    this keeps the first cell that has something in it.
    """
    rows = []
    with open(metadata_path, mode="r", newline="", encoding="utf-8-sig") as csvfile:
        reader = csv.reader(csvfile)
        headers = [_normalize_key(header) for header in next(reader, [])]
        for cells in reader:
            row = {header: "" for header in headers if header}
            for header, cell in zip(headers, cells):
                if header and not row[header]:
                    row[header] = cell.strip()
            rows.append(row)
    return rows


def find_csv_match(input_path: str, metadata_path: str) -> dict:
    """The field-sheet row for a night folder, or {} if there is none.

    A row fits when either:
      * its ``deployment_name`` matches the folder or one up to 4 levels above it. Both
        are prefix-stripped, so 'MarburgBioBlitz_bigpole_TalkApe_2026-06-01' matches
        'TalkApe_2026-06-01'. Matching is case-insensitive;
      * its device is named in the folders and the night falls between its deploy and
        collect dates. Deployment names carry only the day the box was put out, so this is
        what finds every night after the first.

    When several fit, in order: a deployment name on a folder above the night, a site
    named in the folders, a name matching the night folder, then the latest deployment.
    """
    # Walk up to 5 levels: the night folder, then the folders above it.
    names = []
    path = os.path.realpath(input_path)
    for _ in range(5):
        name = os.path.basename(path).strip()
        if not name:
            break
        names.append(name)
        path = os.path.dirname(path)

    own_variants = _prefix_variants(names[0]) if names else set()
    above_variants = set().union(*(_prefix_variants(name) for name in names[1:]))
    words = {word for name in names for word in re.split(r"[_\s]+", name.lower()) if word}
    plain_names = [_plain(name) for name in names]
    night = _night_date(names[0]) if names else None

    fits = []
    device_known = False
    for row in _read_field_sheet(metadata_path):
        dep_name = (row.get("deployment_name") or "").strip()
        dep_variants = _prefix_variants(dep_name) if dep_name else set()
        above = bool(above_variants & dep_variants)
        own = bool(own_variants & dep_variants)

        device = (get_aliased(row, "device_name") or get_aliased(row, "device")).lower()
        deploy, collect = deployment_dates(row)
        same_device = bool(device) and device in words
        device_known = device_known or same_device
        in_dates = bool(same_device and night and deploy and collect and deploy <= night <= collect)
        if not (above or own or in_dates):
            continue
        site = _plain(get_aliased(row, "site"))
        site_named = len(site) >= 3 and any(site in name for name in plain_names)
        started = deploy.toordinal() if deploy else 0
        fits.append(((above, site_named, own, started), above or own, deploy, collect, row))

    if not fits:
        print(f"❌ No metadata match found for '{os.path.basename(input_path)}' in {metadata_path}")
        if night and device_known:
            print(f"   The sheet has this device, but no deployment whose deploy_date to collect_date includes {night}.")
        else:
            print(f"   Looked for a deployment_name or device_name matching these folders: {names}")
        return {}

    best = max(fit[0] for fit in fits)
    top = [fit for fit in fits if fit[0] == best]
    _, by_name, deploy, collect, row = top[0]
    if len(top) > 1:
        print(f"⚠️ Warning: {len(top)} rows of the sheet fit equally well "
              f"({[fit[4].get('deployment_name') for fit in top]}), using the first one.")
    how = "by name" if by_name else f"by device and dates, {deploy} to {collect}"
    print(f"✅ Matched deployment_name = '{row.get('deployment_name')}' ({how})")
    return row


def find_csv_match_old_onlyparent(input_path: str, metadata_path: str) -> dict:
    """
    Finds a row in the CSV where 'deployment.name' matches the folder name of input_path.
    Tolerates the presence/absence of the first leading prefix on either side.
    Matching is case-insensitive.
    If multiple matches are found, prints a warning and returns only the first one.

    Returns:
        dict: The first matching row as a dict, or {} if no match is found.
    """
    parent_folder = os.path.basename(os.path.dirname(input_path)).strip()
    alt_parent = _without_first_prefix(parent_folder)

    # store variants in lowercase for case-insensitive matching
    folder_variants = {parent_folder.lower(), alt_parent.lower()}

    matches = []
    print(f"scanning for metadata matches... (folder variants: {folder_variants})")

    with open(metadata_path, mode="r", newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            row = _normalize_row(row)
            dep_name = (row.get("deployment_name") or "").strip()
            if not dep_name:
                continue

            alt_dep = _without_first_prefix(dep_name)
            dep_variants = {dep_name.lower(), alt_dep.lower()}

            # if any variant intersects, it's a match
            if folder_variants & dep_variants:
                matches.append(row)

    if not matches:
        print(
            f"⚠️ No match found for '{parent_folder}' (or '{alt_parent}') in {metadata_path}"
        )
        return {}

    if len(matches) > 1:
        print(
            f"⚠️ Warning: Multiple matches found for '{parent_folder}', using the first one."
        )

    print(f"✅ Matched deployment.name = '{matches[0].get('deployment_name')}'")
    return matches[0]


def run(input_path, metadata_path=None, dataset_root=None, manual_metadata=None, overwrite_existing=True,
        device_choice=None):
    """``device_choice``: a full device description chosen in the UI (a standard device
    type, or one found in the photos). It overrides the field sheet and EXIF; None keeps
    what they say. The other parameters are described on ``_run``."""
    return _run(input_path, metadata_path, dataset_root, manual_metadata, overwrite_existing, device_choice)


def _run(input_path, metadata_path=None, dataset_root=None, manual_metadata=None, overwrite_existing=True,
         device_choice=None):
    """Run the metadata-insertion pipeline programmatically.

    Parameters
    ----------
    input_path : str
        Root folder containing Mothbox data (any sub-folder structure).
    metadata_path : str | None
        Path to the CSV field-sheet metadata file.  Required when
        *manual_metadata* is not provided.
    dataset_root : str | None
        Top-level folder for the _processed output tree.  Defaults to
        *input_path* itself.
    manual_metadata : dict | None
        If provided, use this dict directly as the metadata row instead of
        reading from a CSV file.  Keys should match the canonical field names
        in FIELD_ALIASES (e.g. "latitude", "longitude", "crew", ...) but are
        normalized the same way as CSV headers, so case and spacing don't matter.
    """
    global ID_HUMANDETECTIONS, ID_BOTDETECTIONS, INPUT_PATH

    INPUT_PATH = input_path
    _dataset_root = dataset_root or input_path

    # ~~~~~~~~~~~~~~~~ GATHERING DATA ~~~~~~~~~~~~~~~~~~~~~~~~~~

    print("Looking in this folder for MothboxData: " + input_path)

    # Use structure-agnostic discovery: finds JSONs in the _processed tree,
    # scoped to input_path so only the selected deployment is processed.
    hu_matched_img_json_pairs, bot_matched_img_json_pairs = (
        find_detection_matches_processed(_dataset_root, source_folder=input_path)
    )

    print(
        "Found ",
        str(len(hu_matched_img_json_pairs))
        + " pairs of images and HUMAN detection data to insert metadata",
    )
    if len(hu_matched_img_json_pairs) > 0:
        print("example human detection and json pair:")
        print(hu_matched_img_json_pairs[0])

    print(
        "Found ",
        str(len(bot_matched_img_json_pairs))
        + " pairs of images and BOT detection data to insert metadata",
    )
    if len(bot_matched_img_json_pairs) > 0:
        print("example bot detection and json pair:")
        print(bot_matched_img_json_pairs[0])

    if manual_metadata is not None:
        print("ℹ️  Using manually-entered metadata (no CSV file).")
        metadata = _normalize_row(manual_metadata)
    else:
        if not metadata_path:
            print("⚠️  No metadata CSV path provided and no manual metadata given. Skipping.")
            return
        metadata = find_csv_match(input_path, metadata_path)

    if not metadata:
        print("⚠️  Skipping metadata insertion — no metadata available.")
        return

    # ~~~~~~~~~~~~~~~~ Processing Data ~~~~~~~~~~~~~~~~~~~~~~~~~~

    connect_metadata_matched_img_json_pairs(
        hu_matched_img_json_pairs,
        bot_matched_img_json_pairs,
        metadata=metadata,
        overwrite=overwrite_existing,
        device_choice=device_choice,
    )

    print("Finished Attaching Metadata field info")


if __name__ == "__main__":

    print("Starting script to  add metadata to raw iamges")
    args = parse_args()
    ID_BOTDETECTIONS = bool(int(args.ID_Bot))
    ID_HUMANDETECTIONS = bool(int(args.ID_Hum))

    run(args.input_path, args.metadata)