"""Tests made of chosen pictures that exist already, whatever test they come from.

Such a test has the focus "own" and a list "pictures" in place of presets to combine. Pictures with the same motif form a round;
if a contestant has several there, they are sorted by seed and its first one meets the first one of the others, and so on."""
import collections

import llm
from pictures import stored_pictures
from presets import SHAPES, load_library, load_recipe, resolve, text_field
from remarks import parse_marks
from store import LOCK, InputError, fingerprint
from testing import DIMENSIONS, NO_VOTES, heats, load_tests, require_heats, standing, store_new, test_images

MAX_PICTURES = 300
UNKNOWN_TIME = 30  # seconds to paint a picture nobody measured
NOTHING = {"text": "", "hints": ""}


def sources():
    """Key of a picture -> (test, image) it comes from. Copies in other tests (chosen pictures, older rivals) know less about
    it and only count if its own test is gone."""
    found, copy = {}, lambda test, image: test["focus"] == "own" or bool(image.get("rival"))
    for test in load_tests():
        for image in test_images(test):
            if image["key"] not in found or copy(*found[image["key"]]) and not copy(test, image):
                found[image["key"]] = test, image
    return found


def labels(info, source):
    """What a picture was made of, to name the contestants after it."""
    test, image = source or ({"name": info.get("made_for")}, {"names": {}, "writer": None})
    writer, names = image["writer"] or {}, image["names"]
    known = {"models": names.get("models") or info.get("model"), "llms": names.get("llms") or writer.get("model"), "writers": names.get("writers") or writer.get("name")}
    return {**{label: value for kind, label in DIMENSIONS.items() if (value := known.get(kind) or names.get(kind))}, **({"Test": test["name"]} if test["name"] else {})}


def motif_of(info, source):
    return source[1]["prompt"]["name"] if source else info.get("prompt") or "Ohne Motiv"


def describe(data):
    """Suggestions for the page: motif and possible names of every picture; deleted ones are left out."""
    if not isinstance(data.get("keys"), list):
        raise InputError("keys: Liste erwartet.")
    with LOCK:
        stored, found = stored_pictures(), sources()
    return {"pictures": [{"key": key, "motif": motif_of(stored[key], found.get(key)), "seed": stored[key].get("request", {}).get("seed"), "labels": labels(stored[key], found.get(key))} for key in data["keys"] if isinstance(key, str) and key in stored]}


def task_of(source):
    """What a picture had to show, with the style and perspective of its test."""
    if not source:
        return {"de": ""}
    test, image = source
    prompt = image["prompt"]
    task = {name: prompt[name] for name in ("story", "people", "background") if prompt.get(name)}
    if task or prompt.get("look"):
        task |= {"look": llm.style_of(prompt, test), "view": llm.view_of(prompt, test)}
    return {**task, "de": prompt.get("de") or ("" if "story" in task else llm.fill(prompt.get("text") or "", {"style": ""}).strip())}


def model_of(info):
    """The image model as in the order that painted the picture. The order has the whole prompt, so there is no prefix."""
    request = info["request"]
    sample, size = request.get("sample_params", {}), (request["width"], request["height"])
    shape = min(SHAPES, key=lambda name: abs(SHAPES[name][0] / SHAPES[name][1] - size[0] / size[1]))
    model = {"name": info.get("model") or request["model"]["recipe"], "base": request["model"]["recipe"], "lora": request["lora"], "prefix": "", "scale": size[0] / SHAPES[shape][0], "seconds": info.get("seconds") or UNKNOWN_TIME}
    if "sample_steps" in sample:
        model["steps"] = sample["sample_steps"]
    if "guidance" in sample:
        model["cfg"] = sample["guidance"]["txt_cfg"]
    return {**model, "id": "picked-" + fingerprint(model)}, shape


def parse_pictures(data):
    """Entries {key, contestant, motif} -> pictures of a test. Without a contestant it is the image model, without a motif the one it was painted for."""
    entries = data["pictures"]
    if not isinstance(entries, list) or not 2 <= len(entries) <= MAX_PICTURES or not all(isinstance(entry, dict) and isinstance(entry.get("key"), str) for entry in entries):
        raise InputError(f"pictures: Liste mit 2 bis {MAX_PICTURES} Einträgen {{key, contestant, motif}} erwartet.")
    stored, found, pictures = stored_pictures(), sources(), {}
    for entry in entries:
        key, info = entry["key"], stored.get(entry["key"])
        if not info or "request" not in info:
            raise InputError(f"Das Bild {key[:40]} gibt es nicht (mehr).")
        if key in pictures:
            raise InputError(f"Das Bild {key} ist doppelt.")
        model, shape = model_of(info)
        name = text_field(entry, "contestant", 120, required=False) or labels(info, found.get(key)).get(DIMENSIONS["models"], model["name"])
        motif = text_field(entry, "motif", 120, required=False) or motif_of(info, found.get(key))
        pictures[key] = {"key": key, "picked": key, "model": model, "names": {"own": name}, "name": name, "seed": info["request"]["seed"], "text": info["request"]["prompt"], "source": None, "writer": None,
                         "prompt": {**task_of(found.get(key)), "id": "round-" + fingerprint(motif), "name": motif, "shape": shape}}
    return list(pictures.values())


def form_rounds(pictures):
    """Decide who meets whom (slot), and drop the task of a motif if its pictures were painted for different ones."""
    rounds = collections.defaultdict(list)
    for picture in pictures:
        rounds[picture["prompt"]["id"]].append(picture)
    for members in rounds.values():
        tasks = {(picture["prompt"].get("story"), picture["prompt"]["de"]) for picture in members}
        numbers, alone = collections.Counter(), len({picture["name"] for picture in members}) == 1
        for picture in sorted(members, key=lambda picture: picture["seed"]):
            numbers[picture["name"]] += 1
            picture["slot"] = 1 if alone else numbers[picture["name"]]
            if len(tasks) > 1 or tasks == {(None, "")}:
                picture["prompt"] = {**{name: value for name, value in picture["prompt"].items() if name not in ("story", "people", "background", "view")}, "de": picture["prompt"]["name"]}
    return pictures


def draft(data):
    library, pictures = load_library(), form_rounds(parse_pictures(data))
    models = {picture["model"]["id"]: picture["model"] for picture in pictures}
    return {"focus": "own", "judge_question": "", "pictures": pictures, "models": list(models.values()), "prompts": list({picture["prompt"]["id"]: picture["prompt"] for picture in pictures}.values()), "looks": [], "views": [], "writers": [], "llms": [],
            "judges": resolve("judges", data.get("judges"), library, "Bewerter", required=False), "default_look": NOTHING, "default_view": NOTHING, "seeds": list(range(1, max(picture["slot"] for picture in pictures) + 1)),
            "recipes": {model["base"]: load_recipe(model["base"]) or {"models": {}, "defaults": {}} for model in models.values()},
            "marks": parse_marks(data.get("marks") or []), "default_marks": library["marks"] if data.get("default_marks", True) else [], "errors": {}, "judge_errors": {}}


def plan(data):
    """What there is to vote on; alone = pictures without an opponent."""
    with LOCK:
        rounds = heats(draft(data))
    sizes = [len(heat["entries"]) for heat in rounds]
    return {"heats": sum(size > 1 for size in sizes), "alone": sizes.count(1), "duels": sum(standing(heat, NO_VOTES)[2] for heat in rounds)}


def create(data):
    with LOCK:  # no picture can be deleted in the meantime
        test = draft(data)
        require_heats(test)
        return store_new(test, data)
