"""Export and import of a whole test as one ZIP file, so that it can be repeated as exactly as possible:

  test.json              settings with copies of all presets and recipes, seeds, every picture with its exact order to
                         sd-server and the text the language model wrote, model files with checksums, server image
  votes/<voter>.jsonl    optional: votes of the user and of the judges, needed to restore the result
  remarks/<person>.json  optional: marks, notes and stars of people about the pictures
  results/<voter>.json   optional: ranking, duels, faults and notes; result.md is the short version for people
  images/<key>.png       optional: the pictures

API keys are never part of it, only name and address of the connections.
"""
import json
import os
import re
import time
import zipfile

import remarks
from presets import list_loras, load_library, load_recipe, with_adults_rule
from store import APP, LOCK, InputError, cache_path, is_cached, read_json, text_path, write_file, write_json
from testing import build_request, humans_of, judges_of, load_test, result, test_images, test_path, votes_path

FORMAT = "local-image-blindtest"
MAX_JSON, MAX_PICTURE = 50_000_000, 60_000_000
BROKEN = "Die Datei ist kein vollständiger Export eines Tests."


# --- export ----------------------------------------------------------------------

def identity(image):
    """Finds the same picture again after an import, whatever its key is and before its text is restored."""
    return json.dumps([image["prompt"]["id"], image["names"], image.get("picked") or (image["seed"] if image.get("rival") else image["slot"]), bool(image.get("rival"))], sort_keys=True)


def all_voters(test):
    """Ids of everybody whose votes may exist."""
    return [*dict(humans_of(test)), *dict(judges_of(test))]


def picture_entry(image):
    text = read_json(text_path(image["source"])) if image["source"] else None
    made = read_json(cache_path(image["key"], "json"), {}) if is_cached(image["key"]) else {}
    request = build_request(image["model"], image["text"], image["prompt"]["shape"], image["seed"]) if image["text"] else None
    return {"identity": identity(image), "key": image["key"], "contestant": image["name"], "motif": image["prompt"]["name"], "seed": image["seed"], "request": request,
            "written": text, "created": made.get("created"), "seconds": made.get("seconds"), "server": made.get("server")}


def models_of(test):
    """Image models of a test, also those of the older pictures it competes with."""
    return test["models"] + [picture["model"] for picture in test.get("against", {}).get("pictures", [])]


def used_files(test):
    """Weights and LoRAs of the test with size, source and checksum."""
    known = {entry["dest"]: entry for entry in read_json(f"{APP}/server.json", {}).get("files", [])}
    names = {name for recipe in test["recipes"].values() for name in recipe["models"].values() if isinstance(name, str)}
    names |= {f"loras/{lora['path']}" for model in models_of(test) for lora in model["lora"]}
    return [known.get(name, {"dest": name}) for name in sorted(names)]


def describe(test_id):
    """Everything but the pictures: (content of test.json, voter -> votes, person -> remarks)."""
    with LOCK:
        test, connections = load_test(test_id), load_library()["connections"]
        used = {entry["connection"] for kind in ("writers", "judges", "llms") for entry in test[kind]}
        votes = {}
        for voter in all_voters(test):
            if os.path.exists(votes_path(test_id, voter)):
                with open(votes_path(test_id, voter), encoding="utf-8") as file:
                    votes[voter] = file.read()
        content = {"format": FORMAT, "version": 1, "exported": time.strftime("%Y-%m-%d %H:%M"), "server_image": read_json(f"{APP}/server.json", {}).get("image"), "files": used_files(test),
                   "connections": [{name: c[name] for name in ("id", "name", "url")} for c in connections if c["id"] in used], "test": test, "pictures": [picture_entry(image) for image in test_images(test)]}
        keys = {entry["key"] for entry in content["pictures"]}
        said = {voter: {key: remark for key, remark in remarks.remarks_of(voter).items() if key in keys} for voter in dict(humans_of(test))}
    return content, votes, said


def summary_text(results):
    """The results as Markdown tables."""
    lines = []
    for shown in results:
        voter = next((v["name"] for v in shown["voters"] if v["id"] == shown["view"]), "allen Menschen zusammen")
        lines += [f"# {shown['name']}: Wertung von {voter}", "", "| Motiv | Kandidat | Punkte | Platz 1 | Duelle gewonnen | Gleich gut | Unbrauchbar | Sterne |", "|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r['group'] or 'Gesamt'} | {r['name']} | {r['points']} | {r['firsts']} | {r['won']} von {r['duels']} | {r['tied']} | {r['unusable']} | {'–' if r['stars'] is None else r['stars']} |" for r in shown["rows"]]
        lines += ["", "| Was | Besser | Schlechter | Duelle | Unterschied |", "|---|---|---|---|---|"]
        lines += [f"| {d['what']} | {d['better']} | {d['worse']} | {d['won']} : {d['lost']} | {'deutlich' if d['clear'] else 'nicht gesichert'} |" for d in shown["direct"]] + [""]
    return "\n".join(lines)


def export(test_id, stream, with_results, with_pictures):
    """Write the ZIP file to a stream; pictures are packed one by one."""
    content, votes, said = describe(test_id)
    results = [result(test_id, voter) for voter in votes] if with_results else []
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("test.json", json.dumps(content, ensure_ascii=False, indent=1))
        if results:
            archive.writestr("result.md", summary_text(results))
        for shown in results:
            archive.writestr(f"results/{shown['view'] or 'user'}.json", json.dumps(shown, ensure_ascii=False, indent=1))
        for voter, lines in votes.items() if with_results else ():
            archive.writestr(f"votes/{voter or 'user'}.jsonl", lines)
        for voter, pictures in said.items() if with_results else ():
            if pictures:
                archive.writestr(f"remarks/{voter or 'user'}.json", json.dumps(pictures, ensure_ascii=False, indent=1))
        for key in dict.fromkeys(entry["key"] for entry in content["pictures"]) if with_pictures else ():
            if is_cached(key):
                archive.write(cache_path(key), f"images/{key}.png", zipfile.ZIP_STORED)


def file_name(test_id):
    name = re.sub(r"[^A-Za-z0-9]+", "-", load_test(test_id)["name"]).strip("-")[:60]
    return f"blindtest-{name or 'test'}-{test_id}.zip"


# --- import ----------------------------------------------------------------------

def read_member(archive, name, limit):
    """Content of one file in the archive, None if it is missing."""
    if name not in archive.namelist():
        return None
    with archive.open(name) as file:
        data = file.read(limit + 1)
    if len(data) > limit:
        raise InputError(f"{name} ist zu groß.")
    return data


def upgrade(test):
    """Tests of older versions. Then, every motif had a kind that decided about style and perspective."""
    test.setdefault("text_per_seed", True)  # every repetition used to have a text of its own
    if "default_views" not in test:
        return test
    styles, views = test.pop("styles"), test.pop("default_views")
    before = {kind: part.get("before") for writer in test["writers"] for kind, part in writer.pop("by_type", {}).items()}
    for prompt in [*test["prompts"], *(picture["prompt"] for picture in test.get("against", {}).get("pictures", []))]:
        kind = prompt.pop("type")
        if "story" in prompt:
            prompt["look"], prompt["view"] = prompt.get("look") or before.get(kind) or styles[kind], prompt.get("view") or views[kind]
    for name in ("types", "matching_only"):
        test.pop(name, None)
    return {**test, "default_look": {"text": styles["re"], "hints": ""}, "default_view": {"text": views["re"], "hints": ""}}


def adopt(content, warnings):
    """The exported test with a new id. salt keeps the order of the pairs and its texts apart from those of other tests."""
    source, library = content["test"], load_library()
    test = upgrade({name: value for name, value in source.items() if name not in ("id", "revision")})
    test |= {"salt": source.get("salt") or source["id"], "state": "finished" if source.get("state") == "finished" else "paused", "errors": {}, "judge_errors": {},
             "redo": {str(key): int(seed) for key, seed in source.get("redo", {}).items()}}
    test["writers"] = [{**writer, "template": with_adults_rule(writer["template"])} for writer in test["writers"]]
    test |= {name: remarks.parse_marks(test[name]) for name in ("marks", "default_marks") if name in test}
    names = [judge["id"] for judge in test["judges"]] + [human["id"] for human in test.get("humans", [])] + [picture["key"] for picture in [*test.get("against", {}).get("pictures", []), *test.get("pictures", [])]]
    if not all(re.fullmatch(r"[A-Za-z0-9-]+", name) for name in names):
        raise InputError(BROKEN)  # they become part of file names
    mine, theirs = {c["id"]: c for c in library["connections"]}, {c["id"]: c for c in content["connections"]}
    for entry in (entry for kind in ("writers", "judges", "llms") for entry in test[kind]):
        if entry["connection"] not in mine:
            old = theirs.get(entry["connection"], {"name": "unbekannt", "url": ""})
            entry["connection"] = next((c["id"] for c in mine.values() if c["url"] == old["url"]), entry["connection"])
            if entry["connection"] not in mine:
                warnings.add(f"Die Verbindung „{old['name']}“ ({old['url']}) fehlt hier. Vorhandene Texte und Bewertungen bleiben, neue sind damit nicht möglich.")
    return test


def compare_setup(test, warnings):
    """What would make new pictures differ from the exported ones."""
    for base, recipe in test["recipes"].items():
        now = load_recipe(base)
        if now is None:
            warnings.add(f"Das Rezept „{base}“ ist hier nicht installiert.")
        elif (now["models"], now["defaults"]) != (recipe["models"], recipe["defaults"]):
            warnings.add(f"Das Rezept „{base}“ ist hier anders eingestellt, neue Bilder können abweichen.")
    for path in sorted({lora["path"] for model in models_of(test) for lora in model["lora"]} - set(list_loras())):
        warnings.add(f"Die LoRA „{path}“ fehlt hier.")


def restore_texts(test, saved):
    """Store what the language model wrote, so that the same prompts are used again."""
    for image in test_images(test):
        entry = saved.get(identity(image), {})
        if image["source"] and entry.get("written") and not os.path.exists(text_path(image["source"])):
            if not isinstance(entry["written"]["text"], str):
                raise InputError(BROKEN)
            write_json(text_path(image["source"]), entry["written"])


def restore_pictures(archive, images, saved, name):
    """Unpack pictures the cache does not have; returns old key -> new key."""
    keys = {}
    for image in images:
        entry = saved.get(identity(image))
        if not entry or not image["text"]:
            continue
        keys[entry["key"]] = image["key"]
        data = None if is_cached(image["key"]) else read_member(archive, f"images/{entry['key']}.png", MAX_PICTURE)
        if data and data.startswith(b"\x89PNG"):
            write_json(cache_path(image["key"], "json"), {"model": image["model"]["name"], "prompt": image["prompt"]["name"], "made_for": name, "settings": "", "seconds": entry["seconds"], "server": entry.get("server"),
                                                         "request": build_request(image["model"], image["text"], image["prompt"]["shape"], image["seed"]), "created": entry["created"] or ""})
            write_file(cache_path(image["key"]), data)
    return keys


def restored_votes(lines, keys):
    """The votes with the present keys of the pictures."""
    result = []
    for entry in map(json.loads, lines.decode().splitlines()):
        if not all(key in keys for key in entry["pair"]):
            continue
        moved = {name: {keys[key]: value for key, value in entry.get(name, {}).items() if key in keys} for name in ("marks", "notes", "stars")}
        result.append(json.dumps({**entry, **moved, "pair": [keys[key] for key in entry["pair"]], "answer": keys.get(entry["answer"], entry["answer"])}, ensure_ascii=False) + "\n")
    return "".join(result).encode()


def restored_remarks(data, lines, keys):
    """Marks, notes and stars of one person with the present keys; older exports have them in the votes."""
    said = {keys[key]: remark for key, remark in json.loads(data).items() if key in keys} if data else remarks.in_votes(map(json.loads, (lines or b"").decode().splitlines()))
    return remarks.parse_remarks({"marks": {key: remark.get("marks", []) for key, remark in said.items()}, "notes": {key: remark.get("note", "") for key, remark in said.items()}, "stars": {key: remark.get("stars") for key, remark in said.items()}})


def load(file):
    """Import an exported test as a new, paused one."""
    warnings = set()
    try:
        with zipfile.ZipFile(file) as archive, LOCK:
            content = json.loads(read_member(archive, "test.json", MAX_JSON) or b"{}")
            if content.get("format") != FORMAT or content.get("version") != 1:
                raise InputError(BROKEN)
            test, saved = adopt(content, warnings), {entry["identity"]: entry for entry in content["pictures"]}
            compare_setup(test, warnings)
            restore_texts(test, saved)
            keys = restore_pictures(archive, test_images(test), saved, test["name"])
            votes = {voter: restored_votes(data, keys) for voter in all_voters(test) if (data := read_member(archive, f"votes/{voter or 'user'}.jsonl", MAX_JSON))}
            said = {(voter, name): restored_remarks(read_member(archive, f"remarks/{voter or 'user'}.json", MAX_JSON), votes.get(voter), keys) for voter, name in humans_of(test)}
            test["id"] = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(2).hex()}"
            test["name"] = f"{test['name']} (Import)"
            for voter, lines in votes.items():
                write_file(votes_path(test["id"], voter), lines)
            for (voter, name), pictures in said.items():
                remarks.save_remarks(voter, name, pictures, fill=True)
            write_json(test_path(test["id"]), test)
    except InputError:
        raise
    except (zipfile.BadZipFile, KeyError, TypeError, AttributeError, ValueError, IndexError) as error:
        raise InputError(f"{BROKEN} ({error!r})") from error
    return {"id": test["id"], "name": test["name"], "warnings": sorted(warnings), "missing": sum(not is_cached(image["key"]) for image in test_images(test))}
