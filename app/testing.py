"""Tests: which pictures belong to one, who competes with whom, votes and ranking."""
import collections
import glob
import hashlib
import itertools
import json
import math
import os
import re
import statistics
import time

import llm
import remarks
from presets import SHAPES, default_of, load_library, load_recipe, number, resolve, resolve_llms, text_field
from store import DATA, LOCK, InputError, fingerprint, is_cached, read_json, text_path, write_file, write_json

PLACE_POINTS = (3, 2, 1)
MAX_SEEDS = 10
MODEL_SWITCH_SECONDS = 20
PRESET_KINDS = ("models", "prompts", "looks", "views", "writers", "judges")
DIMENSIONS = {"models": "Bildmodell", "looks": "Stil", "views": "Perspektive", "prompts": "Prompt-Fassung", "writers": "Anweisung", "llms": "Sprachmodell", "own": "Eigene Auswahl"}  # what contestants can differ in
USER = ""  # voter id of somebody who gave no alias; others have human_id(alias), judges the id of their preset
ALIAS = 40  # longest alias
NO_ALIAS = "Ohne Alias"
ORDERS = ("auto", "steps", "parallel")  # who may use the graphics card at the same time, see workers.py


# --- pictures of a test ------------------------------------------------------

def build_request(model, text, shape, seed):
    """The job for sd-server. Only deviations from the recipe are sent."""
    width, height = (int(side * model.get("scale", 1)) for side in SHAPES[shape])
    body = {"model": {"recipe": model["base"]}, "prompt": model["prefix"] + text, "width": width, "height": height, "seed": seed, "lora": model["lora"]}
    sample = {}
    if "steps" in model:
        sample["sample_steps"] = model["steps"]
    if "cfg" in model:
        sample["guidance"] = {"txt_cfg": model["cfg"]}
    return {**body, "sample_params": sample} if sample else body


def image_key(model, text, shape, seed, recipe):
    """Same key = same picture. Contains the recipe's files and defaults, so a changed recipe is a miss.
    The server version is not part of it: another build may differ slightly, but not in quality."""
    defaults = {name: value for name, value in recipe["defaults"].items() if name not in ("width", "height")}
    return fingerprint({**build_request(model, text, shape, seed), "model": recipe["models"], "defaults": defaults})


TEXTS = {}  # text key -> prompt written by a model; files never change


def written_text(key):
    if key not in TEXTS and (stored := read_json(text_path(key))):
        TEXTS[key] = stored["text"]
    return TEXTS.get(key)


def attempt_of(test, seed):
    """Repetitions share one text, so that nothing but the seed differs. Tests of the preparation may ask for a new one each time."""
    return seed if test.get("text_per_seed") else test["seeds"][0]


def texts_of(test, prompt, seed):
    """Every text for a motif: names (what it was made of), prompt or None while it is not written, key of the writer's text, writer.
    A test of prompt versions needs no writers, a test of writers no finished versions."""
    texts = []
    if test["focus"] not in ("writers", "llms"):
        finished_texts = [({"prompts": label}, text) for label, text in prompt.get("variants", {}).items()] + ([({}, prompt["text"])] if "text" in prompt else [])
        texts += [(names, llm.fill(text, {"style": llm.style_of(prompt, test)}), None, None) for names, text in finished_texts]
    if "story" in prompt and test["focus"] != "prompts":
        for writer in test["writers"]:
            for choice in test["llms"] or [None]:
                asked = {**writer, "connection": choice["connection"], "model": choice["model"]} if choice else writer
                key = llm.text_key(asked, prompt, attempt_of(test, seed), test)
                text = written_text(key)
                texts.append(({"writers": writer["name"], **({"llms": choice["name"]} if choice else {})}, text and llm.finished(asked, prompt, test, text), key, asked))
    return texts


def settings_of(test, prompt):
    """Every combination of the chosen styles and perspectives a motif can show: (names, what to change in the motif).
    A name is only given to what differs."""
    options = []
    for kind, field, needs in (("looks", "look", "style"), ("views", "view", "story")):
        presets = test[kind] if fits(prompt, needs) else []
        named = len(test[kind]) > 1 or test["focus"] == kind
        options.append([({kind: preset["name"]} if named else {}, {field: preset["text"], f"{field}_hints": preset.get("hints", "")}) for preset in presets] or [({}, {})])
    for look_name, look in options[0]:
        for view_name, view in options[1]:
            yield {**look_name, **view_name}, {**look, **view}


def failures(test):
    """Every picture that could not be made, grouped by the reason."""
    reasons = collections.defaultdict(list)
    for image in test_images(test):
        if reason := failure(test, image):
            reasons[reason].append(f"{image['prompt']['name']} · {' · '.join(image['names'].values())} · Seed {image['seed']}")
    return [{"reason": reason, "pictures": pictures} for reason, pictures in reasons.items()]


IMAGES = {}  # (test id, revision) -> test_images() once every text is written; nothing changes after that


def test_images(test):
    """All pictures of a test, ordered by model to avoid loading weights again and again. A picture
    whose text is not written yet has a placeholder as key."""
    version = test.get("id"), test.get("revision", 0)
    if version in IMAGES:
        return IMAGES[version]
    images = list(test.get("pictures", []))  # chosen ones, see selection.py
    for model in () if images else sorted(test["models"], key=lambda m: m["base"]):
        recipe = test["recipes"][model["base"]]
        for prompt in test["prompts"]:
            for chosen, changes in settings_of(test, prompt):
                shown = {**prompt, **changes}
                for seed in test["seeds"]:
                    for names, text, source, writer in texts_of(test, shown, seed):
                        names = {"models": model["name"], **chosen, **names}
                        key = image_key(model, text, prompt["shape"], seed, recipe) if text else "pending-" + fingerprint([source, names, seed])
                        images.append({"key": key, "model": model, "names": names, "name": name_of(test, names), "prompt": shown, "seed": seed, "slot": seed, "text": text, "source": source, "writer": writer})
    images = [redone(test, image) for image in images + older_pictures(test)]
    if "id" in test and all(image["text"] for image in images):
        IMAGES[version] = images
    return images


def redone(test, image):
    """The picture that took the place of one that went wrong, see redo_picture: same order, another seed. Its slot, the seed that
    decides which pictures compete, stays."""
    while image["text"] and test.get("redo", {}).get(image["key"], 0) > image["seed"]:
        seed = test["redo"][image["key"]]
        key = image_key(image["model"], image["text"], image["prompt"]["shape"], seed, test["recipes"][image["model"]["base"]])
        image = {**image, "key": key, "seed": seed, "redone": image.get("redone", 0) + 1}
    return image


def older_pictures(test):
    """Pictures of the older test this one competes with. The first seed there meets the first seed here, and so on."""
    against = test.get("against")
    slots = dict(zip(against["seeds"], test["seeds"], strict=False)) if against else {}
    slot_there = lambda picture: picture.get("slot", picture["seed"])  # copies of older versions have no slot
    return [{**picture, "name": f"alt: {picture['name']}", "rival": True, "slot": slots[slot_there(picture)], "source": None, "writer": None} for picture in (against or {}).get("pictures", []) if slot_there(picture) in slots]


def own_pictures(test):
    """Finished pictures a test painted itself."""
    return [image for image in test_images(test) if not image.get("rival") and is_cached(image["key"])]


def motif_content(prompt):
    """What a motif shows: the story, else the description, else the prompt."""
    return " ".join((prompt.get("story") or prompt.get("de") or json.dumps([prompt.get("text"), prompt.get("variants")])).split())


def same_motif(one, two):
    """Presets keep their id; motifs sent by another program or imported are recognised by what they show, so
    other prompts for the same scene still meet."""
    return one["id"] == two["id"] and not one["id"].startswith("sent-") or motif_content(one) == motif_content(two)


def pick_against(wanted, test, old):
    """Copies of the pictures of an older test that show the motifs of the new one. `old` helps when that test was deleted meanwhile."""
    if not isinstance(wanted, dict) or not isinstance(wanted.get("id"), str):
        raise InputError("against: {id, contestants} erwartet.")
    source, copy = read_json(test_path(wanted["id"])), (old or {}).get("against") or {}
    if source:
        name, seeds, pictures, recipes = source["name"], source["seeds"], own_pictures(source), source["recipes"]
    elif copy.get("id") == wanted["id"]:
        name, seeds, pictures, recipes = copy["name"], copy["seeds"], copy["pictures"], old["recipes"]
    else:
        raise InputError("Den Test, gegen den angetreten werden soll, gibt es nicht mehr.")
    names = wanted.get("contestants") or sorted({picture["name"] for picture in pictures})
    chosen = []
    for picture in pictures:
        motif = next((prompt for prompt in test["prompts"] if same_motif(prompt, picture["prompt"])), None)
        if motif and picture["name"] in names:
            chosen.append({**{field: picture[field] for field in ("key", "model", "names", "name", "seed", "slot", "text")}, "prompt": {**picture["prompt"], "id": motif["id"]}})
    if not chosen:
        raise InputError(f"„{name}“ hat zu den gewählten Motiven und Kandidaten keine fertigen Bilder.")
    test["recipes"] = {**{picture["model"]["base"]: recipes[picture["model"]["base"]] for picture in chosen}, **test["recipes"]}
    return {"id": wanted["id"], "name": name, "seeds": seeds, "contestants": sorted({picture["name"] for picture in chosen}), "pictures": chosen}


def carry_votes(test):
    """Decisions between two older pictures were already made there, if that test asked the same question."""
    source = read_json(test_path(test["against"]["id"]))
    if not source or source["focus"] != test["focus"]:
        return
    keys, judges = {picture["key"] for picture in test["against"]["pictures"]}, {judge["id"]: judge for judge in source["judges"]}
    if "humans" in source:
        update_test(test["id"], lambda stored: stored.update(humans=source["humans"]))
    for voter in [*dict(humans_of(source)), *(judge["id"] for judge in test["judges"] if judge["id"] in judges and not settings_differ(judge, judges[judge["id"]]))]:
        lines = [line for line in load_votes(source, voter).lines.values() if keys.issuperset(line["pair"])]
        if lines:
            write_file(votes_path(test["id"], voter), "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode())


def failure(test, image):
    """Why a picture cannot be made, None if nothing went wrong."""
    return test["errors"].get(image["key"]) or test["errors"].get(image["source"])


def name_of(test, names):
    """Name of a contestant: only what the test is about, or everything if it has no focus."""
    return names[test["focus"]] if test["focus"] else " · ".join(names.values())


# --- timing ------------------------------------------------------------------

def settings_id(model):
    return json.dumps([model["base"], model["lora"], model.get("steps"), model.get("scale", 1)])


TIMES = collections.defaultdict(list)  # settings_id -> measured seconds


def load_times():
    for path in glob.glob(f"{DATA}/cache/*.json"):
        info = read_json(path)
        if info.get("seconds"):
            TIMES[info["settings"]].append(info["seconds"])


def remaining_seconds(images):
    """Estimate for the pictures that are not in the cache."""
    missing = {image["key"]: image["model"] for image in images if not is_cached(image["key"])}.values()
    each = sum(statistics.median(TIMES[settings_id(model)] or [model["seconds"]]) for model in missing)
    return round(each + MODEL_SWITCH_SECONDS * len({model["base"] for model in missing}))


# --- create and store ----------------------------------------------------------

def test_path(test_id, suffix="json"):
    if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{4}", test_id):
        raise InputError("Unbekannter Test.")
    return f"{DATA}/tests/{test_id}.{suffix}"


def load_test(test_id):
    test = read_json(test_path(test_id))
    if test is None:
        raise InputError("Unbekannter Test.")
    return test


def load_tests():
    """All tests, oldest first (the id starts with the date)."""
    return [read_json(path) for path in sorted(glob.glob(f"{DATA}/tests/*.json"))]


def update_test(test_id, change):
    """Change a stored test under the lock; a test deleted in the meantime stays deleted."""
    with LOCK:
        test = read_json(test_path(test_id))
        if test is not None:
            change(test)
            write_json(test_path(test_id), test)


def reject_twins(presets, fields):
    """Two presets with identical settings would show the same picture twice."""
    seen = {}
    for preset in presets:
        look = json.dumps([preset.get(field) or None for field in fields], sort_keys=True)
        if look in seen:
            raise InputError(f"„{seen[look]}“ und „{preset['name']}“ haben dieselben Einstellungen.")
        seen[look] = preset["name"]


def reject_ignored_choices(test):
    """A perspective that a writer does not pass on would look like a result."""
    for writer in test["writers"]:
        for prompt in test["prompts"]:
            if "story" in prompt and test["focus"] != "prompts" and any(llm.drops_view(writer, {**prompt, **changes}) for _, changes in settings_of(test, prompt)):
                raise InputError(f"Der Aufbereiter „{writer['name']}“ gibt die gewählte Perspektive nicht weiter. Ergänze {{view}} in seiner Anweisung.")


def plain_choice(choice):
    return {"connection": choice["connection"], "model": choice["model"]}


def fits(prompt, needs, least=2):
    """Whether a motif can show the difference: it needs a story, a gap for the style or several versions."""
    texts = [*prompt.get("variants", {}).values(), *([prompt["text"]] if "text" in prompt else [])]
    return {"": True, "story": "story" in prompt, "variants": len(prompt.get("variants", {})) >= least,
            "style": all("{style}" in text for text in texts)}[needs]


def check_focus(test, foci, least):
    """A test compares one thing: at least two of it (one against an older test), everything else equal within a comparison."""
    reasons = {"story": "braucht den Text einer Geschichte", "variants": f"braucht mindestens {least} Prompt-Fassungen", "style": "braucht den Platzhalter {style} im Prompt"}
    for focus in foci:
        if focus["id"] == test["focus"] and focus["id"] != "prompts" and len(test[focus["id"]]) < least:
            raise InputError(f"Verglichen werden {focus['name']}: bitte mindestens {least} auswählen.")
        if focus["id"] == test["focus"]:
            for prompt in test["prompts"]:
                if not fits(prompt, focus["needs"], least):
                    raise InputError(f"„{prompt['name']}“ passt nicht zum Vergleich von {focus['name']}: Das Motiv {reasons[focus['needs']]}.")
    if test["focus"] == "writers" and len({(w["connection"], w["model"]) for w in test["writers"]}) > 1 and not test["llms"]:
        raise InputError("Die Aufbereiter nutzen verschiedene Sprachmodelle. Bitte ein Sprachmodell für alle festlegen, sonst ist unklar, woran ein Unterschied liegt.")


def choose_seeds(test, count, fresh, start=1):
    """The first seeds; with fresh=true the first ones none of the pictures exists for."""
    while True:
        test["seeds"] = list(range(start, start + count))
        taken = [image["seed"] for image in test_images(test) if is_cached(image["key"])] if fresh else []
        if not taken:
            return
        start = max(taken) + 1


def draft_test(data, old=None):
    """Turn the form or the request of another program into a test. `old`: the test it replaces; its copies
    stand in for presets that were deleted or sent by another program. A new test names such a test as `base`."""
    library, copies = load_library(), old or (load_test(data["base"]) if data.get("base") else None)
    if copies and "pictures" in copies:
        raise InputError("Ein Test aus ausgewählten Bildern lässt sich nicht neu zusammenstellen. Bitte einen neuen anlegen.")
    for kind in PRESET_KINDS if copies else ():
        known = {preset["id"] for preset in library[kind]}
        library[kind] = library[kind] + [preset for preset in copies[kind] if preset["id"] not in known]
    if data.get("order", "auto") not in ORDERS:
        raise InputError(f"order: {', '.join(ORDERS)} erwartet.")
    count = int(number(data.get("count", 1), 1, MAX_SEEDS, "Bilder je Motiv"))
    focus = next((f for f in library["foci"] if f["id"] == data.get("focus")), None)
    if data.get("focus") and not focus:
        raise InputError(f"focus: {', '.join(f['id'] for f in library['foci'])} oder leer erwartet.")
    llms = resolve_llms(data.get("llms"), library)
    if llms:  # they replace whatever the writers name
        library["defaults"] = {**library["defaults"], "writers": plain_choice(llms[0])}
        library["writers"] = [{**writer, **plain_choice(llms[0])} for writer in library["writers"]]
    prompts = resolve("prompts", data.get("prompts"), library, "Motiv")
    has_story = any("story" in prompt for prompt in prompts) and data.get("focus") != "prompts"
    test = {"focus": focus["id"] if focus else "", "judge_question": focus["judge"] if focus else "", "models": resolve("models", data.get("models"), library, "Bildmodell"), "prompts": prompts,
            "looks": resolve("looks", data.get("looks"), library, "Stil", required=False), "views": resolve("views", data.get("views"), library, "Perspektive", required=False),
            "writers": resolve("writers", data.get("writers") if has_story else [], library, "Aufbereiter", required=False), "llms": llms if has_story else [],
            "judges": resolve("judges", data.get("judges"), library, "Bewerter", required=False),
            "default_look": default_of(library, "look"), "default_view": default_of(library, "view"), "text_per_seed": bool(data.get("text_per_seed")), "order": data.get("order", "auto"),
            "marks": remarks.parse_marks(data.get("marks") or []), "default_marks": library["marks"] if data.get("default_marks", True) else [], "errors": {}, "judge_errors": {}, "redo": {} if data.get("fresh") or not copies else copies.get("redo", {}), **({"salt": old["salt"]} if old and "salt" in old else {})}
    check_focus(test, library["foci"], 1 if data.get("against") else 2)
    if has_story and not test["writers"] and any("story" in p and "variants" not in p for p in prompts):
        raise InputError("Für Geschichten bitte mindestens einen Aufbereiter wählen.")
    reject_ignored_choices(test)
    test["recipes"] = {model["base"]: load_recipe(model["base"]) for model in test["models"]}
    missing = [model["name"] for model in test["models"] if not test["recipes"][model["base"]]]
    if missing:
        raise InputError(f"Rezept fehlt für: {', '.join(missing)}")
    reject_twins([{"scale": 1, **m} for m in test["models"]], ("base", "lora", "prefix", "steps", "cfg", "scale"))
    reject_twins(test["writers"], ("connection", "model", "template", "extra"))
    choose_seeds(test, count, bool(data.get("fresh")), 1 if not old else old["seeds"][-1] + 1 if data.get("fresh") else old["seeds"][0])
    if data.get("against"):
        test["against"] = pick_against(data["against"], test, old)
    return test


def comparable(test):
    """Number of heats with something to compare."""
    return sum(len(heat["entries"]) > 1 for heat in heats(test, only_ready=False))


def plan(data):
    """What a test would cost, shown before it is started."""
    test = draft_test(data, load_test(data["edit"]) if data.get("edit") else None)
    images = test_images(test)
    texts = {image["source"] for image in images if image["source"] and not image["text"]}
    return {"total": len(images), "cached": sum(is_cached(i["key"]) for i in images), "seconds": remaining_seconds(images), "texts": len(texts),
            "heats": comparable(test), "seeds": test["seeds"]}


def require_heats(test):
    if not comparable(test):
        raise InputError("Es gibt nichts zu vergleichen: mindestens zwei passende Kandidaten oder zwei Bilder je Motiv wählen.")


def create_test(data):
    test = draft_test(data)
    require_heats(test)
    return store_new(test, data)


def store_new(test, data):
    """Give a drafted test its name and id and start it."""
    name = text_field(data, "name", 120, required=False) or time.strftime("Test vom %d.%m.%Y %H:%M")
    test |= {"id": f"{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(2).hex()}", "name": name, "state": "running"}
    with LOCK:
        write_json(test_path(test["id"]), test)
        if "against" in test:
            carry_votes(test)
    return {"id": test["id"]}


def against_choice(test):
    """The older test in the form of the page: chosen contestants and all it has."""
    if "against" not in test:
        return None
    chosen, source = test["against"], read_json(test_path(test["against"]["id"]))
    return {"id": chosen["id"], "name": chosen["name"], "contestants": chosen["contestants"], "all": sorted({image["name"] for image in own_pictures(source)}) if source else chosen["contestants"]}


def configuration(test):
    """The choices a test was made of, to edit it. extras: copies of presets the library no longer has."""
    library = load_library()
    extras = {kind: [p for p in test[kind] if p["id"] not in {q["id"] for q in library[kind]}] for kind in PRESET_KINDS}
    return {**{kind: [preset["id"] for preset in test[kind]] for kind in PRESET_KINDS}, "name": test["name"], "focus": test["focus"], "llms": [plain_choice(choice) for choice in test["llms"]], "count": len(test["seeds"]), "text_per_seed": bool(test.get("text_per_seed")), "order": test.get("order", "auto"), "marks": test.get("marks", []), "default_marks": bool(test.get("default_marks", True)), "against": against_choice(test), "own_contestants": sorted({image["name"] for image in own_pictures(test)}), "extras": extras}


def update_test_from(test_id, data):
    """Replace the choices of a test by new ones, with the present version of every preset. Votes stay valid for all
    pictures that are still part of it; those of a judge with other instructions or another model are dropped."""
    with LOCK:
        old = load_test(test_id)
        test = draft_test(data, old)
        require_heats(test)
        test |= {"id": test_id, "name": text_field(data, "name", 120, required=False) or old["name"], "state": "running", "revision": old.get("revision", 0) + 1, "humans": old.get("humans", [])}
        before = {judge["id"]: judge for judge in old["judges"]}
        for judge in test["judges"]:
            if judge["id"] in before and settings_differ(before[judge["id"]], judge):
                forget_votes(test_id, judge["id"])
        write_json(test_path(test_id), test)
        IMAGES.pop((test_id, old.get("revision", 0)), None)
    return {"id": test_id}


def refresh_test(test_id):
    """Take over presets that were changed since the test was made."""
    return update_test_from(test_id, configuration(load_test(test_id)))


def restart_test(test_id):
    """Everything from the beginning: new seeds, so new texts and pictures, present presets, no votes."""
    with LOCK:
        voters = voters_of(load_test(test_id))
        update_test_from(test_id, {**configuration(load_test(test_id)), "fresh": True})
        for voter, _ in voters:
            forget_votes(test_id, voter)
    return {"id": test_id}


def settings_differ(one, two):
    """Whether two versions of a preset would give other results; names, notes and empty fields do not matter."""
    ignored = ("custom", "seconds", "name", "note", "tags", "types", "by_type")  # the last two are of older versions
    kept = [{k: v for k, v in preset.items() if k not in ignored and v not in (None, "", [], {})} for preset in (one, two)]
    return kept[0] != kept[1]


def outdated(test, library):
    """Names of presets that were changed after the test was made. Chosen pictures do not come from any."""
    if "pictures" in test:
        return []
    names = []
    for kind in PRESET_KINDS:
        stored = {preset["id"]: preset for preset in library[kind]}
        for preset in test[kind]:
            now = stored.get(preset["id"])
            if now and kind == "writers" and test["llms"]:
                now = {**now, **plain_choice(test["llms"][0])}
            elif now and "connection" in now and not now["connection"]:
                now = {**now, **library["defaults"].get(kind, {})}
            if now and settings_differ(preset, now):
                names.append(preset["name"])
    return names


def forget_votes(test_id, voter=USER):
    with LOCK:
        if os.path.exists(votes_path(test_id, voter)):
            os.remove(votes_path(test_id, voter))


def reset_votes(test_id, data):
    """Delete the votes of one person ("alias"), of one voter ("voter" = id) or, without either, of everybody; pictures stay."""
    voter = human_id(data["alias"]) if "alias" in data else data.get("voter")
    for known, _ in voters_of(load_test(test_id)):
        if voter in (None, known):
            forget_votes(test_id, known)
    test = load_test(test_id)
    return {} if voter in dict(humans_of(test)) and test["state"] != "finished" else set_state(test_id, "running")


def state_after_change(test):
    """There is something to do again, so a complete or finished test goes on. A paused one with open pictures stays paused."""
    complete = all(is_cached(image["key"]) or failure(test, image) for image in test_images(test))
    return "running" if complete or test["state"] == "finished" else test["state"]


def set_judges(test_id, data):
    """Give a test other judge models; everything else, all pictures and votes stay."""
    with LOCK:
        test, library = load_test(test_id), load_library()
        known = {judge["id"] for judge in library["judges"]}
        library["judges"] = library["judges"] + [judge for judge in test["judges"] if judge["id"] not in known]
        judges, before = resolve("judges", data.get("judges"), library, "Bewerter", required=False), {judge["id"]: judge for judge in test["judges"]}
        for judge in judges:  # votes of an earlier time with other instructions or another model are of no use
            if judge["id"] not in before or settings_differ(before[judge["id"]], judge):
                forget_votes(test_id, judge["id"])
        update_test(test_id, lambda stored: stored.update(judges=judges, judge_errors={}, state=state_after_change(test)))
    return {"id": test_id}


def redo_picture(test_id, data):
    """Paint one picture of a test again because something went wrong: same order, next free seed. The old picture stays in the
    cache and in other tests; votes on it no longer count here."""
    with LOCK:
        test = load_test(test_id)
        images = test_images(test)
        image = next((image for image in images if image["key"] == data.get("picture")), None)
        if not image or not is_cached(image["key"]):
            raise InputError("Dieses Bild gehört nicht (mehr) zum Test oder ist noch nicht gemalt.")
        recipe, seed = test["recipes"][image["model"]["base"]], max(other["seed"] for other in images) + 1
        while is_cached(image_key(image["model"], image["text"], image["prompt"]["shape"], seed, recipe)):
            seed += 1
        update_test(test_id, lambda stored: stored.update(redo={**stored.get("redo", {}), image["key"]: seed}, revision=stored.get("revision", 0) + 1, state=state_after_change(test)))
        IMAGES.pop((test_id, test.get("revision", 0)), None)
    return {"seed": seed}


def claim_votes(data):
    """Votes given before there were aliases become those of a person. Tests that person already voted in are left alone."""
    alias, claimed = text_field(data, "alias", ALIAS), 0
    voter = human_id(alias)
    with LOCK:
        for test in load_tests():
            if os.path.exists(votes_path(test["id"])) and not os.path.exists(votes_path(test["id"], voter)):
                os.rename(votes_path(test["id"]), votes_path(test["id"], voter))
                register(test, alias)
                claimed += 1
        remarks.save_remarks(voter, alias, remarks.remarks_of(USER), fill=True)
    return {"claimed": claimed}


def set_state(test_id, state):
    """Pause, finish (nobody has to vote on the rest) or resume; resuming tries everything that failed again."""
    def change(test):
        test["state"] = state
        if state == "running":
            test["errors"], test["judge_errors"] = {}, {}
    load_test(test_id)
    update_test(test_id, change)
    return {}


def delete_test(test_id):
    """Removes the test and its votes; pictures and texts stay in the cache."""
    base = test_path(test_id, "")
    with LOCK:
        for path in glob.glob(f"{base}json") + glob.glob(f"{base}votes*.jsonl"):
            os.remove(path)
        for version in [version for version in IMAGES if version[0] == test_id]:
            del IMAGES[version]
    return {}


def summary(test):
    """Progress of one test."""
    images = test_images(test)
    unfinished = [i for i in images if not is_cached(i["key"]) and not failure(test, i)]
    ready = heats(test)
    judges = dict(judges_of(test))
    voters = [{"id": voter, "name": name, "human": voter not in judges, "votes": len(votes.lines), "left": sum(standing(h, votes)[2] for h in ready), "error": test["judge_errors"].get(voter)}
              for voter, name in voters_of(test) for votes in [load_votes(test, voter)]]
    return {"id": test["id"], "name": test["name"], "state": test["state"], "total": len(images), "open": len(unfinished),
            "failed": sum(bool(failure(test, i)) for i in images), "failures": failures(test), "seconds": remaining_seconds(unfinished),
            "waiting": comparable(test) - sum(len(h["entries"]) > 1 for h in ready), "voters": voters, "duels": sum(standing(h, NO_VOTES)[2] for h in ready), "against": test["against"]["name"] if "against" in test else None, "focus": test["focus"], "contestants": sorted({image["name"] for image in images}), "models": [m["name"] for m in test["models"]],
            **{kind: [preset["name"] for preset in test[kind]] for kind in ("looks", "views", "llms")},
            "writers": [w["name"] if test["llms"] else f"{w['name']} ({w['model']})" for w in test["writers"]], "changed": outdated(test, load_library()), "prompts": len(test["prompts"]), "motifs": [prompt["name"] for prompt in test["prompts"]], "seeds": test["seeds"]}


# --- who competes with whom ------------------------------------------------------

def knockout(entries, winners):
    """Replay the known votes. Returns (champion, open pair, votes still needed)."""
    need = max(len(entries) - 1, 0)
    while len(entries) > 1:
        following = []
        for first, second in zip(entries[::2], entries[1::2], strict=False):
            winner = winners.get(frozenset((first, second)))
            if winner is None:
                return None, (first, second), need
            following.append(winner)
            need -= 1
        entries = following + entries[len(entries) // 2 * 2:]
    return (entries[0] if entries else None), None, 0


def ranking(entries, winners):
    """Places 1-3 one after the other; only pictures beaten solely by placed ones play for the next place.
    Returns (placed, open pair, votes needed for the current place)."""
    placed, candidates = [], entries
    while candidates and len(placed) < len(PLACE_POINTS):
        winner, pair, need = knockout(candidates, winners)
        if pair:
            return placed, pair, need
        placed.append(winner)
        rest = [entry for entry in entries if entry not in placed]
        candidates = [e for e in rest if not any(winners.get(frozenset((e, other))) == other for other in rest if other != e)]
    return placed, None, 0


def standing(heat, votes):
    """ranking() of one heat for one voter; pictures judged unusable are out."""
    return ranking([key for key in heat["entries"] if key not in votes.unusable], votes.winners)


def shuffled(keys, salt):
    """Stable order that reveals nothing about the model."""
    return sorted(keys, key=lambda key: hashlib.sha256((salt + key).encode()).hexdigest())


def order_salt(test):
    """Imported tests keep the order of the original, otherwise its votes would not answer the same questions."""
    return test.get("salt") or test.get("id", "")


def heats(test, only_ready=True):
    """Groups that are compared with each other. With a focus: pictures that differ only in what the test is about, so every
    duel answers its question; other choices with several values give groups of their own (condition). Without: one motif with
    one seed over all contestants, and if a motif has only one contestant, its seeds compete instead. Failed pictures are left
    out. Contestants with the very same text and settings share one picture: entries maps its key to all of them."""
    everything = [image for image in test_images(test) if not failure(test, image)]
    images, rivals = [image for image in everything if not image.get("rival")], [image for image in everything if image.get("rival")]
    contestants, values = collections.defaultdict(set), collections.defaultdict(set)
    for image in images:
        contestants[image["prompt"]["id"]].add(image["name"])
        for kind, name in image["names"].items():
            values[kind].add(name)
    for image in rivals:
        contestants[image["prompt"]["id"]].add(image["name"])
    grouped = collections.defaultdict(lambda: collections.defaultdict(list))
    for image in images:
        others = tuple((kind, name) for kind, name in image["names"].items() if kind != test["focus"]) if test["focus"] else ()
        seed = image["slot"] if test["focus"] or len(contestants[image["prompt"]["id"]]) > 1 else 0
        grouped[image["prompt"]["id"], seed, others][image["key"]].append(image)
    for (motif, seed, _), entries in grouped.items():
        for image in rivals:  # they meet the new pictures in every group of their motif
            if (image["prompt"]["id"], image["slot"]) == (motif, seed):
                entries[image["key"]].append(image)
    result = []
    for (_, seed, others), entries in grouped.items():
        if not only_ready or all(map(is_cached, entries)):
            order = shuffled(entries, order_salt(test))
            condition = " · ".join(name for kind, name in others if len(values[kind]) > 1)
            prompt = next(image["prompt"] for key in order for image in entries[key] if not image.get("rival"))
            result.append({"prompt": prompt, "seed": seed, "condition": condition, "entries": {key: entries[key] for key in order}})
    return interleave(result)


def interleave(result):
    """First seed of every motif first, so stopping early still covers everything."""
    return sorted(result, key=lambda heat: heat["seed"])


# --- votes ------------------------------------------------------------------------

def human_id(alias):
    """Voter id of a person: the same for every spelling of the alias in upper and lower case."""
    alias = text_field({"alias": alias}, "alias", ALIAS, required=False)
    return "h-" + hashlib.sha256(alias.casefold().encode()).hexdigest()[:12] if alias else USER


def humans_of(test):
    """Everybody who ever voted in a test: (id, alias)."""
    return [(USER, NO_ALIAS), *((human["id"], human["name"]) for human in test.get("humans", []))]


def judges_of(test):
    return [(judge["id"], judge["name"]) for judge in test["judges"]]


def voters_of(test):
    """People with votes or stars (at least one entry, so that programs always find one) and all judges."""
    keys = {image["key"] for image in test_images(test)}
    rated = lambda voter: any("stars" in said for key, said in remarks.remarks_of(voter).items() if key in keys)
    return ([human for human in humans_of(test) if os.path.exists(votes_path(test["id"], human[0])) or rated(human[0])] or [(USER, NO_ALIAS)]) + judges_of(test)


def votes_path(test_id, voter=USER):
    return test_path(test_id, f"votes.{voter}.jsonl" if voter else "votes.jsonl")


Votes = collections.namedtuple("Votes", "lines winners unusable marks notes stars")
NO_VOTES = Votes({}, {}, frozenset(), {}, {}, {})


def vote_lines(test_id, voter):
    """Every stored vote of one voter, oldest first."""
    if not os.path.exists(votes_path(test_id, voter)):
        return []
    with open(votes_path(test_id, voter), encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def load_votes(test, voter=USER):
    """Votes of one voter on pictures that still belong to the test: lines (pair -> stored entry, the last one counts), winners (pair -> key; in a tie
    simply the one shown first, so that the knock-out can go on), unusable pictures, marks (key -> faults), notes (key -> text about this picture), stars (key -> 0 to 5; 0 = unusable). What people say about pictures does not depend on their votes, see remarks.py."""
    votes, keys = Votes({}, {}, set(), {}, {}, {}), {image["key"] for image in test_images(test)}
    entries = [entry for entry in vote_lines(test["id"], voter) if keys.issuperset(entry["pair"])]
    for entry in entries:
        pair = frozenset(entry["pair"])
        votes.lines[pair] = entry
        if entry["answer"] == "unusable":
            votes.unusable.update(pair)
        else:
            votes.winners[pair] = entry["pair"][0] if entry["answer"] == "tie" else entry["answer"]
    said = remarks.remarks_of(voter) if remarks.is_human(voter) else remarks.in_votes(entries)
    for key in keys & said.keys():
        votes.marks[key], votes.notes[key] = said[key].get("marks", []), said[key].get("note", "")
        if (stars := said[key].get("stars")) is not None:
            votes.stars[key] = stars
            (votes.unusable.discard if stars else votes.unusable.add)(key)
    return votes


def decided(votes):
    """The pairs with a real winner: no ties, nothing unusable."""
    return {pair: entry["answer"] for pair, entry in votes.lines.items() if entry["answer"] in pair}


def next_duel(test, voter=USER):
    """The next open pair of a voter: (heat, place it is about, pair, votes left), None if there is none."""
    votes = load_votes(test, voter)
    states = [(heat, *standing(heat, votes)) for heat in heats(test)]
    left = sum(need for *_, need in states)
    for heat, placed, pair, _ in states:
        if pair:
            return heat, len(placed) + 1, shuffled(pair, "side" + order_salt(test) + pair[0]), left
    return None


def question(test_id, alias=""):
    """The next pair for a person without any hint at the models."""
    test, voter = load_test(test_id), human_id(alias)
    duel = next_duel(test, voter)
    waiting = len(heats(test, only_ready=False)) - len(heats(test))
    if not duel:
        return {"pair": None, "left": 0, "waiting": waiting, "voted": len(load_votes(test, voter).lines)}
    heat, place, pair, left = duel
    prompt, votes = heat["prompt"], load_votes(test, voter)
    return {"pair": pair, "known_marks": remarks.marks_of(test), "marks": {key: votes.marks.get(key, []) for key in pair},
            "notes": {key: votes.notes.get(key, "") for key in pair}, "stars": {key: votes.stars.get(key) for key in pair}, "place": place, "left": left, "waiting": waiting, "name": prompt["name"], "repetition": repetition(test, heat), "focus": test["focus"],
            "text": "\n\n".join(filter(None, (prompt.get("story"), prompt.get("de")))) or llm.fill(prompt["text"], {"style": ""}).strip()}


def store_vote(test, voter, entry):
    """Append one decision, only on two pictures that really compete in this test."""
    pair = entry["pair"]
    if not isinstance(pair, list) or len(set(map(str, pair))) != 2 or not any(set(map(str, pair)) <= heat["entries"].keys() for heat in heats(test)):
        raise InputError("Dieses Bildpaar gehört nicht zum Test.")
    if entry["answer"] not in (*pair, "tie", "unusable"):
        raise InputError("answer: eines der beiden Bilder, tie oder unusable erwartet.")
    with LOCK:
        if os.path.exists(test_path(test["id"])):  # deleted while a judge was thinking
            with open(votes_path(test["id"], voter), "a", encoding="utf-8") as file:
                file.write(json.dumps(entry, ensure_ascii=False) + "\n")


def register(test, alias):
    """Remember who voted."""
    voter = human_id(alias)
    if voter not in dict(humans_of(test)):
        update_test(test["id"], lambda stored: stored.update(humans=[*(human for human in stored.get("humans", []) if human["id"] != voter), {"id": voter, "name": alias.strip()}]))


def vote(test_id, data):
    pair = data.get("pair")
    entry = {"pair": pair, "answer": data.get("answer"), "note": text_field(data, "note", 1000, required=False)}
    alias, test = data.get("alias") or "", load_test(test_id)
    said = parse_remarks_on(test, data)
    store_vote(test, human_id(alias), entry)
    if entry["answer"] == "unusable":
        for key in pair:
            said.setdefault(key, {})["stars"] = 0
    register(test, alias)
    remarks.save_remarks(human_id(alias), alias.strip() or NO_ALIAS, said)
    return question(test_id, alias)


def parse_remarks_on(test, data):
    """Marks, notes and stars of a request, only about pictures of the test."""
    said = remarks.parse_remarks(data)
    if not {image["key"] for image in test_images(test)}.issuperset(said):
        raise InputError("Dieses Bild gehört nicht zum Test.")
    return said


def remark(test_id, data):
    """Keep what a person says about pictures at once, without a decision."""
    alias, test = data.get("alias") or "", load_test(test_id)
    said = parse_remarks_on(test, data)
    register(test, alias)
    remarks.save_remarks(human_id(alias), alias.strip() or NO_ALIAS, said)
    return {}


def rate(data):
    """Stars for any pictures, in a test or not: {"alias", "stars": {key: 0 to 5, null = none}}."""
    alias, said = data.get("alias") or "", remarks.parse_remarks({"stars": data.get("stars")})
    if not all(re.fullmatch(r"[0-9a-f]{24}", key) and is_cached(key) for key in said):
        raise InputError("Dieses Bild gibt es nicht mehr.")
    with LOCK:
        for test in load_tests():
            if any(image["key"] in said for image in test_images(test)):
                register(test, alias)
        remarks.save_remarks(human_id(alias), alias.strip() or NO_ALIAS, said)
    return {}


def add_mark(test_id, data):
    """One more mark to choose from in this test."""
    label = text_field(data, "mark", remarks.MARK_LENGTH)
    update_test(load_test(test_id)["id"], lambda stored: stored.update(marks=remarks.parse_marks([*stored.get("marks", []), label])))
    return {"mark": label}


def adopt_old_remarks():
    """Once, when remarks.json does not exist yet: marks and notes used to be part of the votes."""
    if remarks.exists():
        return
    people = {}
    for test in load_tests():
        for voter, name in humans_of(test):
            remarks.merge(people, voter, name, remarks.in_votes(vote_lines(test["id"], voter)), fill=True)
    write_json(remarks.PATH, people)


def undo(test_id, data):
    """Take back a person's last vote on pictures that still belong to the test, "unusable" together with its 0 stars."""
    alias, pair = data.get("alias") or "", ()
    path, keys = votes_path(test_id, human_id(alias)), {image["key"] for image in test_images(load_test(test_id))}
    with LOCK:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as file:
                lines = file.readlines()
            last = max((i for i, line in enumerate(lines) if keys.issuperset(json.loads(line)["pair"])), default=None)
            write_file(path, "".join(line for i, line in enumerate(lines) if i != last).encode())
            if last is not None and (entry := json.loads(lines[last]))["answer"] == "unusable":
                pair = [key for key in entry["pair"] if remarks.remarks_of(human_id(alias)).get(key, {}).get("stars") == 0]
    remarks.save_remarks(human_id(alias), alias.strip() or NO_ALIAS, {key: {"stars": None} for key in pair})
    return question(test_id, alias)


# --- result -------------------------------------------------------------------------

def is_clear(won, lost):
    """Two-sided sign test: would this score be rare (below 5 %) if both were equally good?"""
    total = won + lost
    return 2 * sum(math.comb(total, k) for k in range(max(won, lost), total + 1)) / 2 ** total < 0.05


Voter = collections.namedtuple("Voter", "id name weight votes")  # somebody whose votes count in a result


def pool(view):
    """The votes of several voters as one: the weighted majority decides about every pair and about unusable pictures."""
    ballots, touched, unusable = collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter()
    marks, notes, stars = (collections.defaultdict(list) for _ in range(3))
    for voter in view:
        for pair, entry in voter.votes.lines.items():
            ballots[pair][entry["answer"]] += voter.weight
        for key, value in voter.votes.stars.items():
            stars[key].append((value, voter.weight))
        for key in {key for pair in voter.votes.lines for key in pair} | voter.votes.stars.keys():
            touched[key] += voter.weight
            unusable[key] += voter.weight * (key in voter.votes.unusable)
        for key, labels in voter.votes.marks.items():
            marks[key] += [label for label in labels if label not in marks[key]]
        for key, note in voter.votes.notes.items():
            if note:
                notes[key].append(note if len(view) == 1 else f"{voter.name}: {note}")
    lines = {pair: {"pair": sorted(pair), "answer": majority(pair, ballot)} for pair, ballot in ballots.items()}
    return Votes(lines, {}, {key for key, weight in unusable.items() if 2 * weight > touched[key]}, marks, {key: " / ".join(texts) for key, texts in notes.items()},
                 {key: sum(value * weight for value, weight in given) / sum(weight for _, weight in given) for key, given in stars.items()})


def majority(pair, ballot):
    """The better picture, "unusable" if nobody saw more in them, else "tie"."""
    one, two = pair
    if ballot[one] != ballot[two]:
        return one if ballot[one] > ballot[two] else two
    return "unusable" if set(+ballot) == {"unusable"} else "tie"


def shared_places(placed, votes):
    """Places of one voter as key -> [points, share of the first place]; neighbours judged equally good share theirs."""
    groups = []
    for key in placed:
        tied = groups and votes.lines.get(frozenset((groups[-1][-1], key)), {}).get("answer") == "tie"
        groups[-1].append(key) if tied else groups.append([key])
    shares, start = {}, 0
    for group in groups:
        points = sum(PLACE_POINTS[start:start + len(group)]) / len(group)
        shares |= {key: [points, (start == 0) / len(group)] for key in group}
        start += len(group)
    return shares


def heat_points(heat, view):
    """Points of one heat, the weighted mean of everybody who placed something: key -> [points, share of first places]."""
    totals, weights = collections.defaultdict(lambda: [0, 0]), 0
    for voter in view:
        shares = shared_places(standing(heat, voter.votes)[0], voter.votes)
        weights += voter.weight * bool(shares)
        for key, (points, first) in shares.items():
            totals[key][0] += voter.weight * points
            totals[key][1] += voter.weight * first
    return {key: [value / weights for value in values] for key, values in totals.items()}


def score_table(ready, view, votes, group):
    """Points (places 1-3 = 3/2/1), first places, duels, unusable pictures and mean stars per contestant, in total and for every
    group(heat), e.g. its motif. votes = pool(view)."""
    points, firsts, unusable, winners = collections.Counter(), collections.Counter(), collections.Counter(), decided(votes)
    duels, stars = collections.defaultdict(lambda: [0, 0, 0]), collections.defaultdict(list)  # [won, tied, all], stars of every rated picture
    for heat in ready:
        names = {key: {image["name"] for image in images} for key, images in heat["entries"].items()}
        groups = (group(heat), None)  # None collects the total
        rows_of = lambda key: [(part, name) for part in groups for name in names[key]]
        for key, (scored, first) in heat_points(heat, view).items():
            for row in rows_of(key):
                points[row] += scored
                firsts[row] += first
        for key in votes.unusable & names.keys():
            unusable.update(rows_of(key))
        for row, key in ((row, key) for key in votes.stars.keys() & names.keys() for row in rows_of(key)):
            stars[row].append(votes.stars[key])
        for pair in filter(names.keys().__ge__, votes.lines):
            for row, key in ((row, key) for key in pair for row in rows_of(key)):
                duels[row][0] += winners.get(pair) == key
                duels[row][1] += votes.lines[pair]["answer"] == "tie"
                duels[row][2] += 1
    neat = lambda value: round(value, 1) if round(value, 1) % 1 else round(value)
    rows = [{"group": row[0], "name": row[1], "points": neat(points[row]), "firsts": neat(firsts[row]), "won": won, "tied": tied, "duels": total, "unusable": unusable[row], "rated": len(stars[row]), "stars": round(statistics.mean(stars[row]), 1) if stars[row] else None}
            for row in {**duels, **unusable, **stars} for won, tied, total in [duels[row]]]
    return sorted(rows, key=lambda row: (row["group"] is not None, row["group"] or "", -row["points"], -row["won"] / max(row["duels"], 1), row["name"]))


def win_range(won, lost):
    """95 % range (Wilson) of the true share of won duels, as percentages; None without a decision."""
    total = won + lost
    if not total:
        return None
    z, share = 1.96, won / total
    middle, width = share + z * z / (2 * total), z * math.sqrt(share * (1 - share) / total + z * z / (4 * total * total))
    return [round(100 * (middle - width) / (1 + z * z / total)), round(100 * (middle + width) / (1 + z * z / total))]


def spread(values):
    """Median, lowest and highest value, None without values."""
    return [round(value, 1) for value in (statistics.median(values), min(values), max(values))] if values else None


def interplay(test, ready, view, votes):
    """How two choices work together, e.g. language model and instruction: points and won duels for every combination. With a
    focus only the pictures of one column ever met, without one all of them did (comparable)."""
    scored = []  # (picture, points in its heat, won, lost)
    for heat in ready:
        points, decisions = heat_points(heat, view), [(set(pair), line["answer"]) for pair, line in votes.lines.items() if pair <= heat["entries"].keys() and line["answer"] in pair]
        if points:
            for key, images in heat["entries"].items():
                won, lost = sum(answer == key for _, answer in decisions), sum(key in pair and answer != key for pair, answer in decisions)
                scored += [(image, points.get(key, [0])[0], won, lost) for image in images if not image.get("rival")]
    values = {kind: sorted({image["names"][kind] for image, *_ in scored if kind in image["names"]}) for kind in DIMENSIONS}
    varied, tables = [kind for kind in DIMENSIONS if len(values[kind]) > 1], []
    for one, two in [(test["focus"], kind) for kind in varied if kind != test["focus"]] if test["focus"] in varied else [] if test["focus"] else itertools.combinations(varied, 2):
        cells = {}
        for row, column in itertools.product(values[one], values[two]):
            found = [entry for entry in scored if entry[0]["names"].get(one) == row and entry[0]["names"].get(two) == column]
            if found:
                won, lost = sum(entry[2] for entry in found), sum(entry[3] for entry in found)
                cells.setdefault(row, {})[column] = {"points": round(statistics.mean(entry[1] for entry in found), 2), "won": won, "decided": won + lost, "pictures": len(found)}
        tables.append({"rows": DIMENSIONS[one], "columns": DIMENSIONS[two], "row_names": values[one], "column_names": values[two], "cells": cells, "comparable": not test["focus"]})
    return tables


def statistics_of(test, ready, view, votes):
    """Numbers beyond the ranking: speed, reliability, and the ranking for each repetition."""
    painting, writing, points = (collections.defaultdict(list) for _ in range(3))
    for image in test_images(test):
        made = read_json(f"{DATA}/cache/{image['key']}.json", {}) if is_cached(image["key"]) else {}
        text = read_json(text_path(image["source"]), {}) if image["source"] else {}
        for times, seconds in ((painting, made.get("seconds")), (writing, text.get("seconds"))):
            if isinstance(seconds, (int, float)) and seconds:
                times[image["name"]].append(seconds)
    for heat in ready:
        scored = heat_points(heat, view)
        for name in {image["name"] for images in heat["entries"].values() for image in images} if scored else ():
            points[name].append(max((scored.get(key, [0])[0] for key, images in heat["entries"].items() if name in {image["name"] for image in images}), default=0))
    rows = []
    for total in (row for row in score_table(ready, view, votes, lambda heat: "") if row["group"] is None):
        name, lost = total["name"], total["duels"] - total["won"] - total["tied"] - sum(1 for pair, line in votes.lines.items() if line["answer"] == "unusable" and any(
            pair <= heat["entries"].keys() and any(image["name"] == total["name"] for key in pair for image in heat["entries"][key]) for heat in ready))
        rate, mean = win_range(total["won"], max(lost, 0)), statistics.mean(points[name]) if points[name] else 0
        seconds = spread(painting[name])
        rows.append({"name": name, "pictures": len(painting[name]), "seconds": seconds, "writing": spread(writing[name]), "win_rate": round(100 * total["won"] / (total["won"] + lost)) if total["won"] + lost > 0 else None, "win_range": rate,
                     "mean_points": round(mean, 2), "deviation": round(statistics.pstdev(points[name]), 2) if points[name] else None, "points_per_minute": round(60 * mean / seconds[0], 1) if seconds else None})
    number_of = lambda heat: repetition(test, heat) and f"{repetition(test, heat)[0]}. Wiederholung"
    repetitions = [row for row in score_table(ready, view, votes, number_of) if row["group"]] if len({number_of(heat) for heat in ready}) > 1 else []
    return {"contestants": rows, "repetition": repetitions}


def fault_table(ready, votes):
    """How many pictures of each contestant got which fault mark."""
    counts = collections.defaultdict(collections.Counter)
    for heat in ready:
        for key in votes.marks.keys() & heat["entries"].keys():
            for name in {image["name"] for image in heat["entries"][key]}:
                counts[name].update(votes.marks[key])
    return [{"name": name, "marks": dict(marks.most_common())} for name, marks in sorted(counts.items()) if marks]


def direct_duels(ready, votes):
    """Duels in which only one thing differed, see DIMENSIONS. Ties do not count."""
    wins, winners = collections.Counter(), decided(votes)
    for heat in ready:
        for pair in filter(heat["entries"].keys().__ge__, winners):
            winner = winners[pair]
            loser = next(key for key in pair if key != winner)
            for one in heat["entries"][winner]:
                for two in heat["entries"][loser]:
                    if one.get("rival") or two.get("rival"):
                        wins["Alt gegen neu" if bool(one.get("rival")) != bool(two.get("rival")) else "Alt gegen alt", one["name"], two["name"]] += 1
                        continue
                    differing = [kind for kind in DIMENSIONS if one["names"].get(kind) != two["names"].get(kind)]
                    if len(differing) == 1 and all(differing[0] in image["names"] for image in (one, two)):
                        wins[DIMENSIONS[differing[0]], one["names"][differing[0]], two["names"][differing[0]]] += 1
    rows = []
    for what, one, two in {(what, *sorted(pair)) for what, *pair in wins}:
        better, worse = sorted((one, two), key=lambda name: -wins[what, name, two if name == one else one])
        won, lost = wins[what, better, worse], wins[what, worse, better]
        rows.append({"what": what, "better": better, "worse": worse, "won": won, "lost": lost, "clear": is_clear(won, lost)})
    return sorted(rows, key=lambda row: (row["what"], row["won"] / -(row["won"] + row["lost"]), row["better"]))


def agreement(voters):
    """How often each voter decided like the people, on pairs both have seen. A person is compared with the other people."""
    rows = []
    for voter in voters:
        human, theirs, people = remarks.is_human(voter.id), decided(voter.votes), decided(pool([other for other in voters if remarks.is_human(other.id) and other.id != voter.id]))
        common = theirs.keys() & people.keys()
        if not human or common:
            rows.append({"id": voter.id, "name": voter.name, "human": human, "votes": len(voter.votes.lines), "sure": sum(entry.get("sure", True) for entry in voter.votes.lines.values()),
                         "common": len(common), "same": sum(theirs[pair] == people[pair] for pair in common)})
    return rows


def repetition(test, heat):
    """Which of several repetitions a heat is: [number, all], None if there is only one or if the seeds compete."""
    several = len(test["seeds"]) > 1 and heat["seed"] in test["seeds"]
    return [test["seeds"].index(heat["seed"]) + 1, len(test["seeds"])] if several else None


def motif_result(test, heat, view, votes, voters):
    """Places of one heat with the texts, so that every decision can be followed."""
    points = heat_points(heat, view)
    placed = sorted(points, key=lambda key: (-points[key][0], -points[key][1]))[:len(PLACE_POINTS)]

    def card(key):
        image = heat["entries"][key][0]
        made = read_json(f"{DATA}/cache/{key}.json", {})
        return {"key": key, "seconds": made.get("seconds"), "names": [i["name"] for i in heat["entries"][key]], "seed": image["seed"], "redone": image.get("redone", 0), "marks": votes.marks.get(key, []), "note": votes.notes.get(key, ""), "unusable": key in votes.unusable, "stars": {voter.name: voter.votes.stars[key] for voter in voters if key in voter.votes.stars},
                "request": build_request(image["model"], image["text"], image["prompt"]["shape"], image["seed"])}

    reasons = [{"pair": entry["pair"], "answer": entry["answer"], "by": voter.name, "text": entry.get("reason") or entry.get("note")}
               for voter in view for keys, entry in voter.votes.lines.items() if keys <= heat["entries"].keys() and (entry.get("reason") or entry.get("note"))]
    return {"name": " · ".join(filter(None, (heat["prompt"]["name"], heat["condition"]))), "seed": heat["seed"], "repetition": repetition(test, heat), "open": any(standing(heat, voter.votes)[1] for voter in view),
            "places": [card(key) for key in placed], "others": [card(key) for key in heat["entries"] if key not in placed], "reasons": reasons}


def parse_weights(text):
    """"2,scene=1.5" -> (weight of a person, {voter id: weight}); everything left out has weight 1, 0 = does not count."""
    people, single = 1, {}
    for part in filter(None, (text or "").split(",")):
        voter, equals, value = part.rpartition("=")
        if not re.fullmatch(r"[0-9]{1,3}(\.[0-9]{1,2})?", value):
            raise InputError("Gewichte: Zahlen von 0 bis 999 erwartet, z. B. @all:2,scene=1.5")
        if equals:
            single[voter] = float(value)
        else:
            people = float(value)
    return people, single


def choose_view(voters, wanted):
    """Whose votes count: @humans, @judges or @all, each with optional weights (see parse_weights), or the id of one voter."""
    if match := re.fullmatch(r"@(all|humans|judges)(?::(.*))?", wanted):
        people, single = parse_weights(match[2])
        weighted = [voter._replace(weight=single.get(voter.id, people if remarks.is_human(voter.id) else 1)) for voter in voters if match[1] == "all" or remarks.is_human(voter.id) == (match[1] == "humans")]
        return [voter for voter in weighted if voter.weight]
    wanted = USER if wanted == "user" else wanted  # an empty id cannot be part of an address
    if wanted not in {voter.id for voter in voters}:
        raise InputError("Diesen Bewerter gibt es nicht.")
    return [voter for voter in voters if voter.id == wanted]


def result(test_id, wanted=None):
    """Everything about the votes of a view, see choose_view; shows the names."""
    test, wanted = load_test(test_id), wanted if wanted is not None else "@humans"
    voters = [Voter(voter, name, 1, load_votes(test, voter)) for voter, name in voters_of(test)]
    view = choose_view(voters, wanted)
    ready = [heat for heat in heats(test) if len(heat["entries"]) > 1]
    judges, votes = dict(judges_of(test)), pool(view)
    motifs = [motif_result(test, heat, view, votes, voters) for heat in ready]
    redone_pictures = collections.Counter(name for image in test_images(test) for name in [image["name"]] * image.get("redone", 0))
    return {"id": test_id, "name": test["name"], "state": test["state"], "redone": redone_pictures, "focus": test["focus"], "view": wanted, "voters": [{"id": v.id, "name": v.name, "human": v.id not in judges, "votes": len(v.votes.lines)} for v in voters], "rows": score_table(ready, view, votes, lambda heat: heat["prompt"]["name"]), "interplay": interplay(test, ready, view, votes), "statistics": statistics_of(test, ready, view, votes),
            "direct": direct_duels(ready, votes), "faults": fault_table(ready, votes), "agreement": agreement(voters), "motifs": motifs, "failures": failures(test), "open": sum(m["open"] for m in motifs),
            "waiting": comparable(test) - len(ready)}
