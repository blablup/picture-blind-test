"""Look through the picture cache and clean it up. A picture is in one of three states: part of a test, fits
present presets (a new test would take it from the cache), or unused."""
import collections
import glob
import os
import re
import time

import llm
import remarks
from presets import load_library, load_recipe, number, text_field
from store import DATA, LOCK, InputError, cache_path, read_json
from testing import TEXTS, image_key, load_tests, load_votes, test_images, voters_of

PAGE = 60
STATES = ("test", "preset", "unused")
INFO = {}  # key -> what is stored about the picture; files never change


def stored_pictures():
    """Key -> data of every finished picture."""
    keys = [os.path.basename(path)[:-4] for path in glob.glob(f"{DATA}/cache/*.png")]
    for key in keys:
        if key not in INFO:
            INFO[key] = {**read_json(cache_path(key, "json"), {}), "bytes": os.path.getsize(cache_path(key))}
    return {key: INFO[key] for key in keys}


def used_by_tests():
    """Key of a picture -> names of its tests, and the keys of all texts in use."""
    pictures, texts = collections.defaultdict(list), set()
    for test in load_tests():
        for image in test_images(test):
            texts.add(image["source"])
            if test["name"] not in pictures[image["key"]]:
                pictures[image["key"]].append(test["name"])
    return pictures, texts


def preset_requests(library):
    """Prompt as sent to the image model -> the presets that would send it: (model, text, shape, recipe)."""
    styles, found = [look["text"] for look in library["looks"]], collections.defaultdict(list)
    for prompt in library["prompts"]:
        for text in [*prompt.get("variants", {}).values(), *([prompt["text"]] if "text" in prompt else [])]:
            for style in styles if "{style}" in text else {""}:
                filled = llm.fill(text, {"style": style})
                for model in library["models"]:
                    if recipe := load_recipe(model["base"]):
                        found[model["prefix"] + filled].append((model, filled, prompt["shape"], recipe))
    return found


def fits_preset(key, info, requests):
    request = info.get("request", {})
    return any(image_key(model, text, shape, request["seed"], recipe) == key for model, text, shape, recipe in requests.get(request.get("prompt"), []))


def overview():
    """All pictures, newest first, with their state."""
    with LOCK:
        tests, _ = used_by_tests()
        stored = stored_pictures()
    requests, rows, stars = preset_requests(load_library()), [], remarks.average_stars()
    for key, info in stored.items():
        state = "test" if key in tests else "preset" if fits_preset(key, info, requests) else "unused"
        rows.append({"key": key, "state": state, "tests": tests.get(key, []), "stars": stars.get(key), **info})
    return sorted(rows, key=lambda row: row.get("created", ""), reverse=True)


def chosen(rows, data):
    """The rows a search asks for: words, state, model, minimum age in days, stars ("none" = not rated, "0" = unusable, else at least that many)."""
    words = text_field(data, "text", 300, required=False).lower().split()
    state, model = data.get("state") or "", data.get("model") or ""
    if state and state not in STATES:
        raise InputError(f"state: {', '.join(STATES)} oder leer erwartet.")
    stars = str(data.get("stars") or "")
    if not re.fullmatch("|none|[0-5]", stars):
        raise InputError("stars: none, 0 bis 5 oder leer erwartet.")
    starred = {"": lambda given: True, "none": lambda given: given is None, "0": lambda given: given == 0}.get(stars, lambda given: given is not None and given >= int(stars))
    latest = time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - 86400 * number(data.get("older_days") or 0, 0, 36500, "Alter in Tagen")))

    def fits(row):
        everything = " ".join([row.get("model", ""), row.get("prompt", ""), row.get("made_for", ""), row.get("created", ""), row.get("request", {}).get("prompt", ""), *row["tests"]]).lower()
        return (not state or row["state"] == state) and (not model or row.get("model") == model) and starred(row.get("stars")) and row.get("created", "") <= latest and all(word in everything for word in words)
    return [row for row in rows if fits(row)]


def total(rows):
    return {"count": len(rows), "bytes": sum(row["bytes"] for row in rows)}


def unused_texts():
    """Paths of image prompts written by language models that no test uses any more."""
    _, used = used_by_tests()
    return [path for path in glob.glob(f"{DATA}/texts/*.json") if os.path.basename(path)[:-5] not in used]


def search(data):
    """One page of pictures plus the numbers for the page."""
    rows, start = overview(), int(number(data.get("start") or 0, 0, 10 ** 9, "start"))
    found = chosen(rows, data)
    return {"pictures": found[start:start + PAGE], "found": total(found), "deletable": total([row for row in found if row["state"] != "test"]),
            "states": {state: total([row for row in rows if row["state"] == state]) for state in STATES},
            "models": sorted({row.get("model", "") for row in rows}), "unused_texts": len(unused_texts())}


def rating(name, votes, key):
    """How one voter judged a picture."""
    answers = [entry["answer"] for pair, entry in votes.lines.items() if key in pair]
    return {"name": name, "duels": len(answers), "won": answers.count(key), "tied": answers.count("tie"), "unusable": key in votes.unusable, "marks": votes.marks.get(key, []), "note": votes.notes.get(key, ""), "stars": votes.stars.get(key)}


def usage(test, image):
    """What a picture is in one test, and how it was judged there."""
    ratings = [{**rating(name, load_votes(test, voter), image["key"]), **(remarks.NOTHING if remarks.is_human(voter) else {})} for voter, name in voters_of(test)]  # people: see details()
    writer = image["writer"]
    return {"id": test["id"], "name": test["name"], "focus": test["focus"], "contestant": image["name"], "motif": image["prompt"]["name"],
            "task": image["prompt"].get("story") or image["prompt"]["de"], "writer": writer and f"{writer['name']} ({writer['model']})",
            "ratings": [entry for entry in ratings if entry["duels"] or entry["stars"] is not None]}


def details(key):
    """Everything known about one picture."""
    with LOCK:
        info = stored_pictures().get(key)
        if not info:
            raise InputError("Dieses Bild gibt es nicht mehr.")
        tests = [usage(test, image) for test in load_tests() for image in test_images(test) if image["key"] == key]
    recipe = load_recipe(info.get("request", {}).get("model", {}).get("recipe")) or {}
    return {"key": key, **info, "tests": tests, "remarks": remarks.about(key), "recipe": {"name": recipe.get("name"), "defaults": recipe.get("defaults", {})}}


def delete(data):
    """Delete the pictures with the given keys, or all a search finds ("search"). Pictures of tests always stay."""
    if isinstance(data.get("keys"), list):
        keys = {key for key in data["keys"] if isinstance(key, str)}
        select = lambda rows: [row for row in rows if row["key"] in keys]
    elif isinstance(data.get("search"), dict):
        select = lambda rows: chosen(rows, data["search"])
    else:
        raise InputError("keys (Liste) oder search (Objekt) erwartet.")
    with LOCK:  # no test can be stored in the meantime
        rows = [row for row in select(overview()) if row["state"] != "test"]
        for row in rows:
            os.remove(cache_path(row["key"]))  # the picture first: without it the entry counts as missing
            if os.path.exists(cache_path(row["key"], "json")):
                os.remove(cache_path(row["key"], "json"))
            INFO.pop(row["key"], None)
    return {"deleted": total(rows)}


def delete_texts(_):
    """Delete the unused image prompts."""
    with LOCK:
        paths = unused_texts()
        for path in paths:
            os.remove(path)
            TEXTS.pop(os.path.basename(path)[:-5], None)
    return {"deleted": len(paths)}
