"""Fault marks, notes and stars (0 = unusable, 1 to 5) about single pictures. They belong to a person and a picture, not to a vote: they are there again in
every test with this picture, after voting anew and after taking a vote back. Judges keep theirs with their votes.

  remarks.json   voter id -> {"name": alias, "pictures": {key: {"marks": [...], "note": "...", "stars": 4}}}; without "stars" = not rated
"""
import os
import re
import statistics

from presets import load_library, text_field
from store import DATA, LOCK, InputError, read_json, write_json

PATH = f"{DATA}/remarks.json"
MAX_MARKS, MARK_LENGTH, NOTE_LENGTH, MAX_STARS = 50, 60, 1000, 5
NOTHING = {"marks": [], "note": "", "stars": None}
# The built-in marks used to be German; votes and exports of that time are translated when they are read.
OLD_MARKS = {"Person zu viel": "Extra person", "Person fehlt": "Missing person", "Körperteil zu viel": "Extra body part", "Körperteil fehlt": "Missing body part", "Falsche Handlung": "Wrong action", "Falsches Aussehen": "Wrong appearance",
             "Falsche Kleidung": "Wrong clothes", "Falsche Perspektive": "Wrong perspective", "Gegenstand falsch oder fehlt": "Object wrong or missing", "Falscher Stil": "Wrong style"}


def is_human(voter):
    """People have the id "" or h-<hash>, see testing.human_id; everything else is a judge."""
    return not voter or bool(re.fullmatch(r"h-[0-9a-f]{12}", voter))


# --- marks a test offers -----------------------------------------------------------

def parse_marks(labels):
    """A list of marks without doubles."""
    if not isinstance(labels, list) or len(labels) > MAX_MARKS:
        raise InputError(f"Markierungen: Liste mit höchstens {MAX_MARKS} Texten erwartet.")
    return list(dict.fromkeys(text_field({"Markierung": label}, "Markierung", MARK_LENGTH) for label in labels))


def marks_of(test):
    """The built-in marks, if the test wants them, and its own ones. Tests of older versions have neither field."""
    return list(dict.fromkeys([*test.get("default_marks", load_library()["marks"]), *test.get("marks", [])]))


# --- what people said ----------------------------------------------------------------

def load_remarks():
    return read_json(PATH, {})


def remarks_of(voter):
    """Key of a picture -> {marks, note, stars} of one person."""
    return load_remarks().get(voter, {}).get("pictures", {})


def merge(people, voter, name, changes, fill=False):
    """Put changes (key -> {marks, note and/or stars}) into the content of the file; fill=True keeps what is already there."""
    person = people.setdefault(voter, {"name": name, "pictures": {}})
    for key, change in changes.items():
        now = {**NOTHING, **person["pictures"].pop(key, {})}
        new = {field: value if fill and value != NOTHING[field] else change.get(field, value) for field, value in now.items()}
        if new["stars"] is None:
            del new["stars"]
        if new != {"marks": [], "note": ""}:
            person["pictures"][key] = new
    return people


def save_remarks(voter, name, changes, fill=False):
    if changes:
        with LOCK:
            write_json(PATH, merge(load_remarks(), voter, name, changes, fill))


def parse_remarks(data):
    """The fields marks (key -> labels), notes (key -> text) and stars (key -> 0 to 5) of a request; an empty value (stars: null) removes an earlier one."""
    marks, notes, stars = (data.get(field) or {} for field in ("marks", "notes", "stars"))
    if not all(isinstance(field, dict) for field in (marks, notes, stars)):
        raise InputError("marks, notes und stars: Objekte der Form Bild → Angabe erwartet.")
    if not all(value is None or type(value) is int and 0 <= value <= MAX_STARS for value in stars.values()):
        raise InputError(f"stars: ganze Zahl von 0 (unbrauchbar) bis {MAX_STARS} oder null erwartet.")
    changes = {key: {"marks": parse_marks(labels)} for key, labels in marks.items()}
    for key in notes:
        changes.setdefault(key, {})["note"] = text_field(notes, key, NOTE_LENGTH, required=False)
    for key, value in stars.items():
        changes.setdefault(key, {})["stars"] = value
    return changes


def in_votes(entries):
    """What stored votes say about pictures: those of judges, and of people before remarks.json existed. A judge rates a picture
    in every comparison; the mean counts."""
    said, stars = {}, {}
    for entry in entries:
        for key, labels in entry.get("marks", {}).items():
            said.setdefault(key, {})["marks"] = [OLD_MARKS.get(label, label) for label in labels]
        for key, note in entry.get("notes", {}).items():
            said.setdefault(key, {})["note"] = note
        for key, value in entry.get("stars", {}).items():
            stars.setdefault(key, []).append(value)
            said.setdefault(key, {})["stars"] = statistics.mean(stars[key])
    return said


def about(key):
    """What everybody said about one picture."""
    return [{"name": person["name"], **person["pictures"][key]} for person in load_remarks().values() if key in person["pictures"]]


def average_stars():
    """Key of a picture -> mean of the stars people gave."""
    given = {}
    for person in load_remarks().values():
        for key, said in person["pictures"].items():
            if "stars" in said:
                given.setdefault(key, []).append(said["stars"])
    return {key: round(statistics.mean(values), 1) for key, values in given.items()}


def exists():
    return os.path.exists(PATH)
