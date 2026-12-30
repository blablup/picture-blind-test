"""Files of the blind test app. Everything lives below DATA:

  custom.json                    own presets, LLM connections with their keys
  remarks.json                   marks and notes of people about pictures
  cache/<key>.png|.json          one generated picture and how it was made
  texts/<key>.json               one image prompt written by a language model
  tests/<id>.json                one test with a copy of its presets, so later edits do not change it
  tests/<id>.votes[.judge].jsonl one line per vote of the user or a judge model
"""
import hashlib
import json
import os
import threading

APP = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.environ.get("BLINDTEST_DATA", "data"))
MODELS = os.path.abspath(os.environ.get("BLINDTEST_MODELS", "models"))
LIBRARY = os.path.abspath(os.environ.get("BLINDTEST_LIBRARY") or f"{APP}/library.json")
LOCK = threading.RLock()


class InputError(ValueError):
    """The request cannot be fulfilled; the message is shown to the user."""


def prepare():
    """Create the folders. All files are private: custom.json holds API keys."""
    os.umask(0o077)
    for folder in ("cache", "texts", "tests"):
        os.makedirs(f"{DATA}/{folder}", exist_ok=True)


def read_json(path, default=None):
    """Read a JSON file; a missing file yields the default, a broken one is an error."""
    try:
        with open(path, encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return default


def write_file(path, data):
    """Replace a file in one step, so that a crash never leaves half a file behind."""
    with open(path + ".part", "wb") as file:
        file.write(data)
    os.replace(path + ".part", path)


def write_json(path, value):
    write_file(path, json.dumps(value, ensure_ascii=False, indent=1).encode())


def fingerprint(value):
    """Short hash of any JSON value, used as cache key."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def cache_path(key, suffix="png"):
    return f"{DATA}/cache/{key}.{suffix}"


def is_cached(key):
    return os.path.exists(cache_path(key))


def text_path(key):
    return f"{DATA}/texts/{key}.json"
