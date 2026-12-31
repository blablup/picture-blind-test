"""Blind test of image models and of the way stories become image prompts: choose presets, generate what is
missing through sd-server of stable-diffusion.cpp, vote on pairs without seeing the model, read the ranking.
The page uses the same JSON API that other programs can use, see README.md.

Standard library only, plus Pillow for judge models. Modules: store (files), presets, llm, testing (tests,
duels, ranking), workers (background jobs), app (web server).

Self-check without a server: python3 app.py --check
"""
import json
import os
import re
import shutil
import sys
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

import llm
import pictures
import presets
import remarks
import selection
import testing
import totals
import transfer
import workers
from llm import fill, json_answer, list_models
from store import APP, DATA, LOCK, InputError, cache_path, is_cached, prepare, read_json

PORT = int(os.environ.get("BLINDTEST_PORT", "8013"))
BIND = os.environ.get("BLINDTEST_BIND", "127.0.0.1")  # there is no login: only a container may listen on more
HOSTS = {f"{name}:{PORT}" for name in ("127.0.0.1", "localhost", *os.environ.get("BLINDTEST_HOSTS", "").split())}
MAX_BODY = 5_000_000
MAX_UPLOAD = 4_000_000_000
THUMB_PIXELS = 400


def overview():
    with LOCK:
        tests = [testing.summary(test) for test in reversed(testing.load_tests())]
    return {"tests": tests, **workers.status()}


KIND = "|".join(presets.KINDS)
GET_ROUTES = [
    (r"/api/library", lambda: {**presets.public_library(), "max_seeds": testing.MAX_SEEDS, "server_hint": read_json(f"{APP}/server.json", {}).get("hint", "")}),
    (r"/api/connections/([^/]+)/models", list_models),
    (r"/api/cache/([0-9a-f]{24})", pictures.details),
    (r"/api/tests", overview),
    (r"/api/tests/([^/]+)", lambda test_id: testing.summary(testing.load_test(test_id))),
    (r"/api/tests/([^/]+)/configuration", lambda test_id: testing.configuration(testing.load_test(test_id))),
    (r"/api/tests/([^/]+)/question(?:/([^/]+))?", lambda test_id, alias: testing.question(test_id, unquote(alias or ""))),
    (r"/api/tests/([^/]+)/result(?:/([^/]+))?", testing.result),
]
POST_ROUTES = [
    (rf"/api/({KIND})", presets.save_preset),
    (rf"/api/({KIND})/([^/]+)/delete", lambda kind, preset_id, _: presets.delete_preset(kind, preset_id)),
    (r"/api/defaults", presets.save_defaults),
    (r"/api/cache/search", pictures.search),
    (r"/api/cache/delete", pictures.delete),
    (r"/api/cache/delete-texts", pictures.delete_texts),
    (r"/api/selection", selection.describe),
    (r"/api/statistics", totals.totals),
    (r"/api/plan", lambda data: selection.plan(data) if "pictures" in data else testing.plan(data)),
    (r"/api/tests", lambda data: selection.create(data) if "pictures" in data else testing.create_test(data)),
    (r"/api/tests/([^/]+)/update", testing.update_test_from),
    (r"/api/tests/([^/]+)/refresh", lambda test_id, _: testing.refresh_test(test_id)),
    (r"/api/tests/([^/]+)/restart", lambda test_id, _: testing.restart_test(test_id)),
    (r"/api/tests/([^/]+)/reset", testing.reset_votes),
    (r"/api/tests/([^/]+)/judges", testing.set_judges),
    (r"/api/claim", testing.claim_votes),
    (r"/api/stars", testing.rate),
    (r"/api/tests/([^/]+)/vote", testing.vote),
    (r"/api/tests/([^/]+)/undo", testing.undo),
    (r"/api/tests/([^/]+)/remark", testing.remark),
    (r"/api/tests/([^/]+)/marks", testing.add_mark),
    (r"/api/tests/([^/]+)/redo", testing.redo_picture),
    (r"/api/tests/([^/]+)/finish", lambda test_id, _: testing.set_state(test_id, "finished")),
    (r"/api/tests/([^/]+)/pause", lambda test_id, _: testing.set_state(test_id, "paused")),
    (r"/api/tests/([^/]+)/resume", lambda test_id, _: testing.set_state(test_id, "running")),
    (r"/api/tests/([^/]+)/delete", lambda test_id, _: testing.delete_test(test_id)),
]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        """No access log; errors are printed where they happen."""

    def reply(self, code, data, kind="application/json", cache="no-store"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def reply_json(self, code, value):
        self.reply(code, json.dumps(value, ensure_ascii=False).encode())

    def known_host(self):
        """Other web pages must not reach this server through a DNS name that points to 127.0.0.1."""
        if self.headers.get("Host") in HOSTS:
            return True
        self.reply_json(403, {"error": "Falscher Host."})
        return False

    def dispatch(self, routes, *extra):
        for pattern, action in routes:
            if match := re.fullmatch(pattern, self.path):
                try:
                    return self.reply_json(200, action(*match.groups(), *extra))
                except InputError as error:
                    return self.reply_json(400, {"error": str(error)})
                except Exception as error:  # answer instead of dropping the connection, log the cause
                    print(f"{self.path}: {error!r}", file=sys.stderr, flush=True)
                    return self.reply_json(500, {"error": f"Interner Fehler: {error!r}"})
        return self.reply_json(404, {"error": "Nicht gefunden."})

    def send_export(self, test_id, *parts):
        """A download of unknown length: it ends when the connection is closed."""
        try:
            name = transfer.file_name(test_id)
        except InputError as error:
            return self.reply_json(400, {"error": str(error)})
        self.send_response(200)
        for header, value in (("Content-Type", "application/zip"), ("Content-Disposition", f'attachment; filename="{name}"'), ("Cache-Control", "no-store")):
            self.send_header(header, value)
        self.end_headers()
        try:
            transfer.export(test_id, self.wfile, *parts)
        except OSError as error:  # download cancelled
            print(f"export {test_id}: {error!r}", file=sys.stderr, flush=True)

    def receive_import(self, length):
        """An exported test, up to some gigabytes: goes through a temporary file on the disk."""
        with tempfile.TemporaryFile(dir=DATA) as file:
            while length > 0 and (part := self.rfile.read(min(length, 1 << 20))):
                file.write(part)
                length -= len(part)
            try:
                self.reply_json(200, transfer.load(file))
            except InputError as error:
                self.reply_json(400, {"error": str(error)})

    def do_GET(self):
        if not self.known_host():
            return
        if match := re.fullmatch(r"/api/tests/([^/]+)/export(/results)?(/pictures)?", self.path):
            return self.send_export(match[1], bool(match[2]), bool(match[3]))
        if self.path == "/":
            with open(f"{APP}/index.html", "rb") as file:
                return self.reply(200, file.read(), "text/html; charset=utf-8")
        if match := re.fullmatch(r"/img/([0-9a-f]{24})", self.path):
            if not is_cached(match[1]):
                return self.reply_json(404, {"error": "Bild fehlt."})
            with open(cache_path(match[1]), "rb") as file:
                return self.reply(200, file.read(), "image/png", "max-age=86400")
        if (match := re.fullmatch(r"/thumb/([0-9a-f]{24})", self.path)) and is_cached(match[1]):
            return self.reply(200, llm.small_jpeg(match[1], THUMB_PIXELS), "image/jpeg", "max-age=86400")
        self.dispatch(GET_ROUTES)

    def do_POST(self):
        if not self.known_host():
            return
        # A foreign page cannot send these content types without a preflight, which is never answered.
        length = int(self.headers.get("Content-Length") or 0)
        if self.path == "/api/import" and self.headers.get("Content-Type") == "application/zip":
            if length > min(MAX_UPLOAD, shutil.disk_usage(DATA).free // 3):
                return self.reply_json(413, {"error": "Datei zu groß."})
            return self.receive_import(length)
        if self.headers.get("Content-Type", "").partition(";")[0] != "application/json":
            return self.reply_json(415, {"error": "JSON erwartet."})
        if length > MAX_BODY:
            return self.reply_json(413, {"error": "Anfrage zu groß."})
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return self.reply_json(400, {"error": "Kein gültiges JSON."})
        if not isinstance(data, dict):
            return self.reply_json(400, {"error": "Objekt erwartet."})
        self.dispatch(POST_ROUTES, data)
        workers.retry_now()


def check_ranking():
    """The best three are found for every field size."""
    for size in range(2, 15):
        entries, winners = list(range(size)), {}
        while (state := testing.ranking(entries, winners))[1]:
            winners[frozenset(state[1])] = max(state[1])
        assert state[0] == [size - 1, size - 2, size - 3][:size], (size, state)
    assert testing.win_range(6, 0) == [61, 100] and testing.win_range(5, 5) == [24, 76] and testing.win_range(0, 0) is None
    assert testing.is_clear(9, 1) and not testing.is_clear(6, 4) and not testing.is_clear(3, 0)


def check_pool():
    """Weights decide who prevails; a single voter keeps the plain result."""
    line = lambda answer: {frozenset("ab"): {"pair": ["a", "b"], "answer": answer}}
    voter = lambda name, weight, answer: testing.Voter(name, name, weight, testing.Votes(line(answer), {frozenset("ab"): answer}, set(), {}, {"a": name}, {}))
    answer = lambda *voters: testing.pool(voters).lines[frozenset("ab")]["answer"]
    human, model, other = voter("h", 1, "a"), voter("m", 1, "b"), voter("n", 1, "b")
    assert (answer(human), answer(human, model), answer(human, model, other), answer(human._replace(weight=3), model, other)) == ("a", "tie", "b", "a")
    assert testing.pool([human, model]).notes["a"] == "h: h / m: m" and testing.pool([human]).notes["a"] == "h"
    heat = {"entries": {"a": [], "b": []}}
    assert testing.heat_points(heat, [human]) == {"a": [3, 1], "b": [2, 0]} and testing.heat_points(heat, [human._replace(weight=3), model]) == {"a": [2.75, 0.75], "b": [2.25, 0.25]}
    tied = testing.Voter("t", "t", 1, testing.Votes(line("tie"), {frozenset("ab"): "a"}, set(), {}, {}, {}))
    assert testing.heat_points(heat, [tied]) == {"a": [2.5, 0.5], "b": [2.5, 0.5]}
    assert testing.parse_weights("2,scene=1.5,craft=0") == (2, {"scene": 1.5, "craft": 0}) and testing.parse_weights(None) == (1, {})
    assert testing.human_id(" Anna ") == testing.human_id("anna") != testing.human_id("Ben") and testing.human_id("") == testing.USER


def check_keys():
    """Keys react to settings, not to names; contestants and seeds compete as intended."""
    recipe = {"models": {"diffusion_model": "a"}, "defaults": {"steps": 8, "width": 1024}}
    model = {"id": "m", "name": "M", "base": "b", "lora": [], "prefix": ""}
    key = lambda m=model, text="cat", shape="wide", seed=1, r=recipe: testing.image_key(m, text, shape, seed, r)
    assert key() == key({**model, "name": "other"}) == key({**model, "scale": 1}) == key(r={**recipe, "defaults": {"steps": 8, "width": 512}})
    assert len({key(), key({**model, "steps": 9}), key(seed=2), key(text="dog"), key(shape="tall"), key({**model, "scale": 2}), key(r={**recipe, "models": {"diffusion_model": "b"}})}) == 7
    prompt = {"id": "p", "shape": "wide", "text": "cat"}
    test = {"models": [model], "prompts": [prompt], "writers": [], "seeds": [1, 2, 3], "recipes": {"b": recipe}, "errors": {}, "default_look": {"text": "", "hints": ""}, "default_view": {"text": "", "hints": ""}, "focus": "", "looks": [], "views": [], "llms": []}
    sizes = lambda changes: [len(heat["entries"]) for heat in testing.heats({**test, **changes}, only_ready=False)]
    assert sizes({}) == [3]
    assert sizes({"models": [model, {**model, "id": "n", "name": "N", "prefix": "x "}]}) == [2, 2, 2]
    variants = {"id": "v", "shape": "wide", "variants": {"old": "cat", "new": "dog", "same": "cat"}}
    assert sizes({"prompts": [variants]}) == [2, 2, 2]


    # repetitions share the text of a writer unless the test wants new ones
    story = {"models": [model], "prompts": [{"id": "s", "shape": "wide", "story": "x"}], "writers": [{"name": "W", "connection": "", "model": "", "extra": {}, "template": "{story}"}]}
    sources = lambda changes: len({image["source"] for image in testing.test_images({**test, **story, **changes})})
    assert sources({}) == 1 and sources({"text_per_seed": True}) == 3
    # with a focus only the tested thing differs within a comparison, other choices give comparisons of their own
    looks = [{"name": name, "text": name} for name in ("Oil", "Ink", "Comic")]
    styled = {"focus": "looks", "looks": looks, "prompts": [{**prompt, "text": "{style} cat"}], "models": [model, {**model, "id": "n", "name": "N", "prefix": "x "}], "seeds": [1, 2]}
    assert sizes(styled) == [3, 3, 3, 3]
    assert {heat["condition"] for heat in testing.heats({**test, **styled}, only_ready=False)} == {"M", "N"}
    assert {image["name"] for image in testing.test_images({**test, **styled})} == {"Oil", "Ink", "Comic"}
    assert sizes({"prompts": [variants], "focus": "prompts"}) == [2, 2, 2]


def check_against():
    """Older pictures join the comparison of their motif, seed by seed."""
    recipe = {"models": {"diffusion_model": "a"}, "defaults": {}}
    model = {"id": "m", "name": "M", "base": "b", "lora": [], "prefix": ""}
    prompt = {"id": "p", "shape": "wide", "text": "cat"}
    older = [{"key": f"old{seed}", "model": model, "names": {"models": "Old"}, "name": "Old", "prompt": prompt, "seed": seed, "text": "dog"} for seed in (5, 6, 7)]
    test = {"models": [model], "prompts": [prompt], "writers": [], "seeds": [1, 2], "recipes": {"b": recipe}, "errors": {}, "default_look": {"text": "", "hints": ""}, "default_view": {"text": "", "hints": ""}, "focus": "models", "looks": [], "views": [], "llms": [],
            "against": {"id": "x", "name": "X", "seeds": [5, 6, 7], "pictures": older}}
    for focus in ("models", ""):
        assert [sorted(image["name"] for images in heat["entries"].values() for image in images) for heat in testing.heats({**test, "focus": focus}, only_ready=False)] == [["M", "alt: Old"]] * 2
    # a picture painted again keeps its place, also after a second time and in the older test
    first = testing.image_key(model, "cat", "wide", 1, recipe)
    second = testing.image_key(model, "cat", "wide", 8, recipe)
    again = {**test, "redo": {first: 8, second: 9, "old5": 10}}
    assert [(image["seed"], image["slot"], image.get("redone", 0)) for image in testing.test_images(again)] == [(9, 1, 2), (2, 2, 0), (10, 1, 1), (6, 2, 0)]
    assert [len(heat["entries"]) for heat in testing.heats(again, only_ready=False)] == [2, 2]
    assert testing.same_motif({"id": "sent-0", "text": "a"}, {"id": "own-1", "text": "a"}) and not testing.same_motif({"id": "sent-0", "text": "a"}, {"id": "sent-0", "text": "b"})


def check_answers():
    assert [llm.api_base(url) for url in ("http://a:1", "http://a:1/v1", "https://a/x/v4")] == ["http://a:1/v1", "http://a:1/v1", "https://a/x/v4"]
    assert json_answer('Sure:\n```json\n{"winner": "A"}\n```') == {"winner": "A"} and json_answer("{broken") is None and json_answer("plain") is None
    writer, story, test = {"template": 'Answer {"prompt": "..."}: {story}'}, {"story": "x"}, {"default_look": {"text": "", "hints": ""}, "default_view": {"text": "", "hints": ""}}
    real, llm.chat = llm.chat, lambda *_: "I cannot help with this."
    try:
        llm.write_prompt(writer, story, test)
        raise SystemExit("a refusal was taken for a prompt")
    except RuntimeError as error:
        assert "I cannot help" in str(error)
    finally:
        llm.chat = real
    assert fill('{"prompt": "..."} {story} {other}', {"story": "{style}", "style": "x"}) == '{"prompt": "..."} {style} {other}'


def check_judges():
    """Marks and notes are asked for once, whatever the instruction says itself."""
    assert "{marks}" in llm.judge_template({"template": "{task}"}, ["Own"]) and "note_A" in llm.judge_template({"template": "{task}"}, [])
    assert llm.judge_template({"template": "{marks} note_A stars_A"}, ["Own"]) == "{marks} note_A stars_A" and "{marks}" not in llm.judge_template({"template": "{task}"}, [])


def check_choices():
    """Style and perspective of a motif replace the usual ones; a writer that would drop a perspective is noticed."""
    test = {"default_look": {"text": "Anime.", "hints": "h1"}, "default_view": {"text": "From outside. Everybody is there.", "hints": ""}}
    writer, story = {"template": "{style}|{view}|{view_short}|{hints}|{story}"}, {"story": "x"}
    chosen = {"story": "x", "view": "Wide. Small people.", "view_hints": "h2", "look": "Oil."}
    assert llm.writer_question(writer, story, test) == "Anime.|From outside. Everybody is there.|From outside.|- h1|x"
    assert llm.writer_question(writer, chosen, test) == "Oil.|Wide. Small people.|Wide.|- h2|x"
    assert llm.finished(writer, chosen, test, "t") == "t" and llm.finished({"template": "{story}"}, chosen, test, "t") == "Oil.\nt"
    assert not llm.drops_view(writer, chosen) and not llm.drops_view({"template": "{story}"}, story) and llm.drops_view({"template": "{style}"}, chosen)


def check_selection():
    """Chosen pictures meet by motif; several of one contestant one after the other, or each other if there is no other contestant."""
    make = lambda name, motif, story, seed=1: {"name": name, "seed": seed, "prompt": {"id": motif, "name": motif, "de": "", "story": story}}
    chosen = selection.form_rounds([make("A", "m", "x", 2), make("A", "m", "x"), make("B", "m", "x"), make("A", "n", "x"), make("A", "n", "y")])
    assert [picture["slot"] for picture in chosen] == [2, 1, 1, 1, 1]
    assert [picture["prompt"].get("story") for picture in chosen] == ["x", "x", "x", None, None] and chosen[3]["prompt"]["de"] == "n"
    request = testing.build_request({"base": "b", "lora": [], "prefix": "p ", "scale": 1.5, "steps": 4, "cfg": 2}, "cat", "tall", 7)
    model, shape = selection.model_of({"request": request})
    assert testing.build_request(model, request["prompt"], shape, 7) == request


def check_totals():
    """A duel counts only for the one thing that differs; strong opponents make a win worth more."""
    base = {"base": "k", "model": "k1", "llm": "a", "extra": "", "instruction": "i", "look": "", "view": "", "variant": None, "scene": "s", "text": "one"}
    votes = testing.Votes({frozenset(pair): {"answer": pair[0]} for pair in ("ab", "ac", "ad", "ae")}, {}, set(), {}, {}, {"c": 0, "d": 4})
    made = {"a": base, "b": {**base, "llm": "b", "text": "two"}, "c": {**base, "llm": "b", "instruction": "j", "text": "three"}, "d": {**base, "model": "k2"}, "e": {**base, "base": "m", "model": "m1", "llm": "b"}}
    table = lambda kind, trait: totals.kind_table(kind, votes, made, {found[trait]: found[trait] for found in made.values()}, {key: {"painting": 2, "writing": None} for key in made}, dict.fromkeys(made, "T"))
    assert [(row["name"], row["won"], row["lost"]) for row in table("llms", "llm")["rows"]] == [("a", 1, 0), ("b", 0, 1)]
    assert [table(kind, trait)["duels"] for kind, trait in (("bases", "base"), ("models", "model"), ("writers", "instruction"))] == [1, 2, 0]
    assert [(row["name"], row["stars"], row["rated"]) for row in table("models", "model")["rows"]] == [("k1", 0, 1), ("k2", 4, 1), ("m1", None, 0)]
    power = totals.strengths([("a", "b", 1)] * 6 + [("b", "c", 1)] * 6 + [("d", "c", 1)] * 6)
    assert power["a"][0] > power["b"][0] > power["c"][0] and power["a"][0] > power["d"][0] and abs(totals.strengths([("a", "b", 0.5)])["a"][0]) < 1e-6
    assert totals.display_names([("1", "New"), ("2", "New"), ("1", "Now"), ("1", "Now"), ("3", None)]) == {"1": "Now", "2": "New", "3": "3"} and totals.display_names([("1", "N"), ("2", "N")]) == {"1": "N (1. Fassung)", "2": "N (2. Fassung)"}


def check_search():
    """The search of the picture page combines words, state, model and age."""
    row = {"key": "a", "state": "unused", "tests": [], "bytes": 1, "model": "MOSS", "prompt": "Boat", "created": "2020-01-01 10:00"}
    rows = [row, {**row, "key": "b", "state": "test", "tests": ["Sea"], "created": "2999-01-01 10:00"}]
    keys = lambda **data: [found["key"] for found in pictures.chosen(rows, data)]
    assert keys(older_days=30) == ["a"] and keys(text="moss sea") == [] and keys(text="moss boat", state="unused") == ["a"] and keys(model="Krea") == []
    rows[:] = [{**row, "stars": 0}, {**row, "key": "b"}]
    assert (keys(stars="0"), keys(stars="none"), keys(stars="1")) == (["a"], ["b"], [])


def check_remarks():
    """Later remarks replace earlier ones field by field, empty ones remove them, an import only fills gaps."""
    people = remarks.merge({}, "", "x", {"a": {"marks": ["Blur"], "note": "n"}, "b": {"note": ""}})
    assert people[""]["pictures"] == {"a": {"marks": ["Blur"], "note": "n"}}
    remarks.merge(people, "", "x", {"a": {"marks": [], "note": "other"}, "b": {"marks": ["Dark"]}}, fill=True)
    assert people[""]["pictures"] == {"a": {"marks": ["Blur"], "note": "n"}, "b": {"marks": ["Dark"], "note": ""}}
    remarks.merge(people, "", "x", {"a": {"marks": []}, "b": {"marks": []}})
    assert people[""]["pictures"] == {"a": {"marks": [], "note": "n"}}
    remarks.merge(people, "", "x", {"a": {"stars": 0}, "b": {"stars": 4}})
    remarks.merge(people, "", "x", {"a": {"stars": 5}, "b": {"stars": 5}}, fill=True)
    assert people[""]["pictures"] == {"a": {"marks": [], "note": "n", "stars": 0}, "b": {"marks": [], "note": "", "stars": 4}}
    assert remarks.in_votes([{"stars": {"a": 2}}, {"stars": {"a": 3}}]) == {"a": {"stars": 2.5}} and [llm.stars_in(value) for value in (0, "4", 3.0, "5.0", 6, True, None, "x", [2])] == [0, 4, 3, 5, None, None, None, None, None]
    assert remarks.in_votes([{"marks": {"a": ["Person fehlt", "Own"]}}, {"notes": {"a": "x"}}]) == {"a": {"marks": ["Missing person", "Own"], "note": "x"}}
    assert remarks.marks_of({"default_marks": [], "marks": ["Own"]}) == ["Own"] and remarks.marks_of({})[0] == "Extra person"
    assert remarks.is_human("") and remarks.is_human(testing.human_id("Ann")) and not remarks.is_human("scene")


def main():
    prepare()
    testing.adopt_old_remarks()
    testing.load_times()
    workers.start()
    ThreadingHTTPServer((BIND, PORT), Handler).serve_forever()


if __name__ == "__main__":
    if "--check" in sys.argv:
        check_ranking(), check_pool(), check_keys(), check_against(), check_answers(), check_choices(), check_judges(), check_search(), check_selection(), check_totals(), check_remarks(), print("ok")
    else:
        main()
