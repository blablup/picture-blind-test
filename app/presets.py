"""Presets: image models, motifs, writers (LLM that turns a story into an image prompt), judges
(vision model that votes) and the LLM connections both use. Built-in ones come from library.json."""
import json
import os
import re

from store import APP, DATA, LOCK, MODELS, InputError, read_json, write_json

KINDS = ("models", "prompts", "looks", "views", "connections", "writers", "judges")
SHAPES = {"square": (1024, 1024), "wide": (1216, 832), "tall": (832, 1216)}
SCALES = (0.5, 1, 1.5, 2)
MAX_VARIANTS = 10


ADULTS_RULE = "Nudity or sexual content only with people who are clearly adults. If somebody is or could be under 18, show them clothed and in a non-sexual way."


def with_adults_rule(template):
    """Every writer carries this rule, own ones and those sent by another program too."""
    return template if ADULTS_RULE in template else f"{ADULTS_RULE}\n\n{template}"


def default_of(library, field):
    """The style ("look") or perspective ("view") used when a test chooses none."""
    found = next(preset for preset in library[field + "s"] if preset["id"] == library[f"default_{field}"])
    return {"text": found["text"], "hints": found["hints"]}


def load_own():
    return {kind: [] for kind in KINDS} | {"defaults": {}} | read_json(f"{DATA}/custom.json", {})


def load_library():
    """Built-in presets plus the user's own ones, which are marked with custom=true."""
    library = {kind: [] for kind in KINDS} | read_json(f"{APP}/library.json")
    own = load_own()
    for kind in KINDS:
        library[kind] = library[kind] + [{**preset, "custom": True} for preset in own[kind]]
    library["writers"] = [{**w, "template": with_adults_rule(w["template"])} for w in library["writers"]]
    return {**library, "defaults": own["defaults"]}


def public_library():
    """The library for the page: keys never leave the server."""
    library = load_library()
    library["connections"] = [{**c, "custom": True, "key": "", "has_key": bool(c["key"])} for c in library["connections"]]
    bases = {model["base"] for model in read_json(f"{APP}/library.json")["models"]}
    library["bases"] = {name: base_info(recipe) for name in sorted(bases) if (recipe := load_recipe(name))}
    library["loras"] = list_loras()
    return library


def base_info(recipe):
    defaults = recipe["defaults"]
    return {"name": recipe["name"], "steps": defaults.get("steps"), "cfg": defaults.get("cfg_scale"), "fixed_steps": "custom_sigmas" in defaults}


def load_recipe(name):
    """A recipe of the image server, None if it is not installed."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
        return None
    return read_json(f"{MODELS}/recipes/{name}.json")


def list_loras():
    folder = f"{MODELS}/loras"
    return sorted(name for name in os.listdir(folder) if name.endswith(".safetensors")) if os.path.isdir(folder) else []


# --- validation --------------------------------------------------------------

def text_field(data, name, limit, required=True):
    """A text of the form, without surrounding blanks."""
    value = data.get(name) or ""
    if not isinstance(value, str) or len(value) > limit:
        raise InputError(f"Feld „{name}“ ist kein Text oder länger als {limit} Zeichen.")
    if required and not value.strip():
        raise InputError(f"Feld „{name}“ fehlt.")
    return value.strip()


def number(value, low, high, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise InputError(f"{label}: Zahl zwischen {low} und {high} erwartet.")
    return value


def parse_loras(entries):
    known, loras = list_loras(), []
    for entry in entries or []:
        if not isinstance(entry, dict) or entry.get("path") not in known:
            raise InputError(f"LoRA nicht vorhanden: {entry}")
        loras.append({"path": entry["path"], "multiplier": number(entry.get("multiplier"), -5, 5, "LoRA-Stärke")})
    return loras


def typical_seconds(recipe, library):
    """Duration of a built-in preset with the same weights, as a first guess."""
    for model in library["models"]:
        other = load_recipe(model["base"])
        if other and other["models"] == recipe["models"]:
            return model["seconds"]
    return 60


def parse_model(data, library):
    """An image model preset. `base` is any installed recipe of the image server."""
    recipe = load_recipe(data.get("base"))
    if not recipe:
        raise InputError(f"Unbekanntes Grundmodell: {data.get('base')}")
    prefix = data.get("prefix") or ""  # keeps its trailing blank
    text_field({"prefix": prefix}, "prefix", 300, required=False)
    if data.get("scale", 1) not in SCALES:
        raise InputError("Unbekannte Auflösung.")
    preset = {"name": text_field(data, "name", 80), "base": data["base"], "lora": parse_loras(data.get("lora")), "prefix": prefix,
              "seconds": typical_seconds(recipe, library), "scale": data.get("scale", 1)}
    if data.get("steps") is not None:
        if "custom_sigmas" in recipe["defaults"]:
            raise InputError("Dieses Grundmodell hat eine feste Schrittzahl.")
        preset["steps"] = int(number(data["steps"], 1, 100, "Schritte"))
    if data.get("cfg") is not None:
        preset["cfg"] = number(data["cfg"], 0, 20, "CFG")
    return preset


def parse_variants(variants):
    """Finished prompts of another program for the same motif: label -> prompt."""
    if not isinstance(variants, dict) or not 1 <= len(variants) <= MAX_VARIANTS:
        raise InputError(f"variants: 1 bis {MAX_VARIANTS} Einträge der Form Name → Prompt erwartet.")
    return {text_field({"Name": label}, "Name", 80): text_field({"Prompt": text}, "Prompt", 8000) for label, text in variants.items()}


OLD_KINDS = {"px": ("pixel-art", "scene"), "an": ("anime", "scene"), "fa_an": ("anime", "scene"), "pov": ("realistic", "first_person"), "re": ("realistic", "scene"), "fa_re": ("fantasy-film", "scene")}


def parse_view_and_look(data, library):
    """Programs may fix perspective and style of a single story, in English words or by its kind (`type`, the old way).
    What the test chooses for all motifs counts more."""
    texts = {field: text_field(data, field, 4000, required=False) for field in ("view", "look")}
    if data.get("type") in OLD_KINDS:
        look, view = ({preset["id"]: preset for preset in library[kind]}[name] for kind, name in zip(("looks", "views"), OLD_KINDS[data["type"]], strict=True))
        for field, preset in (("view", view), ("look", look)):
            if not texts[field]:
                texts |= {field: preset["text"], f"{field}_hints": preset["hints"]}
    return {name: text for name, text in texts.items() if text}


def parse_prompt(data, library):
    """A motif: a finished prompt (text), a story for the writers (story), or finished variants with the story they show."""
    if data.get("shape") not in SHAPES:
        raise InputError(f"shape muss {', '.join(SHAPES)} sein.")
    preset = {"name": text_field(data, "name", 120), "tags": text_field(data, "tags", 200, required=False), "shape": data["shape"], "de": text_field(data, "de", 2000, required=False)}
    if data.get("variants"):
        preset["variants"] = parse_variants(data["variants"])
    if data.get("story"):
        preset |= parse_view_and_look(data, library)
        preset |= {"story": text_field(data, "story", 20000), "people": text_field(data, "people", 8000, required=False),
                   "background": text_field(data, "background", 8000, required=False)}
    elif not data.get("variants"):
        preset["text"] = text_field(data, "text", 8000)
    elif not preset["de"]:
        raise InputError("Zu variants gehört story oder de: Bewertet wird, wie gut das Bild dazu passt.")
    return preset


def parse_text(data, library):
    """A style or a perspective in English words, with hints for the language model that writes for it."""
    return {"name": text_field(data, "name", 80), "text": text_field(data, "text", 4000), "hints": text_field(data, "hints", 4000, required=False)}


def parse_connection(data, library):
    """An OpenAI-compatible endpoint. An empty key keeps the stored one, unless the address has changed."""
    url = text_field(data, "url", 300).rstrip("/").removesuffix("/chat/completions")
    if not re.fullmatch(r"https?://[^\s/?#@]+(/[^\s?#]*)?", url):
        raise InputError("Adresse bitte als http(s)://… angeben, z. B. https://server/v1")
    old = next((c for c in library["connections"] if c["id"] == data.get("id")), None)
    key = text_field(data, "key", 500, required=False)
    return {"name": text_field(data, "name", 80), "url": url, "key": key or (old["key"] if old and old["url"] == url else "")}


def parse_llm(data, library):
    """What writers and judges have in common. Without a connection the default model is used."""
    chosen = parse_choice(data, library) if data.get("connection") else {"connection": "", "model": ""}
    extra = data.get("extra") or {}
    if not isinstance(extra, dict) or {"model", "messages", "stream"} & extra.keys():
        raise InputError("Weitere Parameter: JSON-Objekt ohne model, messages und stream erwartet.")
    return {"name": text_field(data, "name", 80), **chosen, "template": text_field(data, "template", 20000), "extra": extra}


def parse_choice(data, library):
    """A connection and one of its models."""
    if data.get("connection") not in [c["id"] for c in library["connections"]]:
        raise InputError("Bitte eine Verbindung wählen.")
    return {"connection": data["connection"], "model": text_field(data, "model", 200)}


def parse_writer(data, library):
    preset = parse_llm(data, library)
    if "{story}" not in preset["template"]:
        raise InputError("Die Anweisung braucht den Platzhalter {story}.")
    if data.get("by_type"):
        raise InputError("by_type gibt es nicht mehr: Hinweise gehören jetzt zu Stil und Perspektive (hints).")
    return preset


def parse_judge(data, library):
    preset = parse_llm(data, library)
    if "{task}" not in preset["template"]:
        raise InputError("Die Anweisung braucht den Platzhalter {task}.")
    return preset


PARSERS = {"models": parse_model, "prompts": parse_prompt, "looks": parse_text, "views": parse_text, "connections": parse_connection, "writers": parse_writer, "judges": parse_judge}


# --- own presets -------------------------------------------------------------

def save_preset(kind, data):
    """Add an own preset, or replace it when the id of an existing own preset is given."""
    with LOCK:
        preset = PARSERS[kind](data, load_library())
        own = load_own()
        known = any(p["id"] == data.get("id") for p in own[kind])
        preset["id"] = data["id"] if known else "own-" + os.urandom(5).hex()
        own[kind] = [p for p in own[kind] if p["id"] != preset["id"]] + [preset]
        write_json(f"{DATA}/custom.json", own)
        return {"id": preset["id"]}


def delete_preset(kind, preset_id):
    with LOCK:
        own = load_own()
        used = [p["name"] for p in own["writers"] + own["judges"] if kind == "connections" and p["connection"] == preset_id]
        used += ["Standardmodell" for choice in own["defaults"].values() if kind == "connections" and choice["connection"] == preset_id]
        if used:
            raise InputError(f"Verbindung wird noch benutzt von: {', '.join(used)}")
        own[kind] = [p for p in own[kind] if p["id"] != preset_id]
        write_json(f"{DATA}/custom.json", own)
        return {}


def save_defaults(data):
    """The model writers and judges use if they name none."""
    with LOCK:
        library, own = load_library(), load_own()
        own["defaults"] = {kind: parse_choice(data[kind], library) for kind in ("writers", "judges") if data.get(kind)}
        write_json(f"{DATA}/custom.json", own)
        return {}


def with_model(kind, preset, library):
    """A copy of a writer or judge that names its model, taken from the defaults if necessary."""
    if kind == "writers":
        preset = {**preset, "template": with_adults_rule(preset["template"])}
    if preset["connection"]:
        return preset
    if kind not in library["defaults"]:
        raise InputError(f"„{preset['name']}“ nutzt das Standardmodell. Bitte unter „Sprachmodelle“ eines festlegen.")
    return {**preset, **library["defaults"][kind]}


def resolve_llms(entries, library):
    """Language models a test uses for all of its writers, instead of the ones the writers name."""
    if not isinstance(entries or [], list) or not all(isinstance(entry, dict) for entry in entries or []):
        raise InputError("llms: Liste der Form {connection, model} erwartet.")
    chosen = [parse_choice(entry, library) for entry in entries or []]
    if len({(c["connection"], c["model"]) for c in chosen}) < len(chosen):
        raise InputError("Jedes Sprachmodell darf nur einmal vorkommen.")
    places, models = {c["id"]: c["name"] for c in library["connections"]}, [c["model"] for c in chosen]
    return [{**c, "name": c["model"] if models.count(c["model"]) == 1 else f"{c['model']} ({places[c['connection']]})"} for c in chosen]


def resolve(kind, entries, library, label, required=True):
    """Presets for a test: ids of stored ones, or complete presets sent by another program."""
    entries = entries or []
    if not isinstance(entries, list):
        raise InputError(f"{kind}: Liste erwartet.")
    stored, chosen = {p["id"]: p for p in library[kind]}, []
    for position, entry in enumerate(entries):
        if isinstance(entry, dict):
            chosen.append({**PARSERS[kind](entry, library), "id": f"sent-{position}"})
        elif entry in stored:
            chosen.append(json.loads(json.dumps(stored[entry])))
        else:
            raise InputError(f"{label} nicht gefunden: {entry}")
    if required and not chosen:
        raise InputError(f"Bitte mindestens ein {label} wählen.")
    names = [preset["name"] for preset in chosen]
    if kind != "prompts" and len(set(names)) < len(names):
        raise InputError(f"{label}: Jeder Name darf nur einmal vorkommen.")
    return [with_model(kind, preset, library) for preset in chosen] if kind in ("writers", "judges") else chosen
