"""End to end against a simulated image server and a simulated language model.

Run with: python3 -m unittest discover tests   (needs Pillow, no GPU, no model)
"""
import base64
import io
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PIL import Image

APP = pathlib.Path(__file__).resolve().parent.parent / "app"
PORT, FAKE = 18013, 18014
RECIPE = {"id": "demo", "name": "Demo", "models": {"diffusion_model": "diffusion_models/demo.gguf"}, "defaults": {"steps": 8, "cfg_scale": 1}}


class Fake(BaseHTTPRequestHandler):
    """Both servers in one: pictures are plain colours, the model writes a fixed prompt and prefers the first picture."""
    jobs, questions, events = {}, [], []

    def log_message(self, *args):
        pass

    def answer(self, value):
        body = json.dumps(value).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("img_gen"):
            self.jobs[str(len(self.jobs))] = request
            self.events.append(("picture", request["model"]["recipe"]))
            return self.answer({"id": str(len(self.jobs) - 1)})
        if self.path.endswith(("generate", "unload?wait=1")):
            self.events.append(("unload", request["model"]))
            return self.answer({})
        content = request["messages"][0]["content"]
        if request["max_tokens"] == 1:
            self.events.append(("load", request["model"]))
            return self.answer({"choices": []})
        self.questions.append(content)
        self.events.append(("text" if isinstance(content, str) else "judge", request["model"]))
        refused = isinstance(content, str) and "REFUSE" in content
        text = "I would rather not." if refused else json.dumps({"prompt": f"a quiet scene by {request['model']}"} if isinstance(content, str) else {"winner": "A", "reason": "ok", "faults_A": ["Wrong style"], "faults_B": ["Wrong style", "Extra person", "made up"], "note_A": "first", "note_B": "second", "stars_A": 4, "stars_B": "3"})
        self.answer({"choices": [{"message": {"content": text}}]})

    def do_GET(self):
        if self.path == "/models":  # like llama-server in router mode
            return self.answer({"data": [{"id": name, "status": {"value": "loaded"}} for name in ("one", "two", "demo")]})
        if self.path == "/api/tags":  # like Ollama
            return self.answer({"models": [{"name": "far:latest", "remote_host": "https://example.com"}]})
        buffer = io.BytesIO()
        Image.new("RGB", (32, 24), (len(self.jobs) % 255, 0, 0)).save(buffer, "PNG")
        self.answer({"status": "completed", "started": 0, "completed": 1000, "result": {"images": [{"b64_json": base64.b64encode(buffer.getvalue()).decode()}]}})


def api(path, body=None, kind="application/json"):
    """Call the app; errors come back as (status, message)."""
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/api/{path}", data, {"Content-Type": kind})) as response:
            raw = response.read()
            return json.loads(raw) if response.headers["Content-Type"] == "application/json" else raw
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)["error"]


def wait(test_id, done):
    for _ in range(300):
        state = api(f"tests/{test_id}")
        if done(state):
            return state
        time.sleep(0.2)
    raise AssertionError(f"timeout: {state}")


class Flow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = pathlib.Path(tempfile.mkdtemp())
        (cls.folder / "models/recipes").mkdir(parents=True)
        (cls.folder / "models/recipes/demo.json").write_text(json.dumps(RECIPE))
        cls.fake = ThreadingHTTPServer(("127.0.0.1", FAKE), Fake)
        threading.Thread(target=cls.fake.serve_forever, daemon=True).start()
        env = {**os.environ, "BLINDTEST_PORT": str(PORT), "BLINDTEST_SERVER": f"http://127.0.0.1:{FAKE}", "BLINDTEST_DATA": str(cls.folder / "data"),
               "BLINDTEST_MODELS": str(cls.folder / "models"), "PYTHONDONTWRITEBYTECODE": "1"}
        cls.app = subprocess.Popen([sys.executable, str(APP / "app.py")], env=env)
        for _ in range(50):
            try:
                api("library")
                break
            except OSError:
                time.sleep(0.2)
        cls.connection = api("connections", {"name": "Fake", "url": f"http://127.0.0.1:{FAKE}/v1", "key": "secret"})["id"]
        api("defaults", {kind: {"connection": cls.connection, "model": "demo"} for kind in ("writers", "judges")})
        cls.models = [api("models", {"name": name, "base": "demo", "steps": steps})["id"] for name, steps in (("Fast", 4), ("Slow", 20))]

    @classmethod
    def tearDownClass(cls):
        cls.app.terminate()
        cls.app.wait()
        cls.fake.shutdown()
        shutil.rmtree(cls.folder)

    def vote(self, test_id, alias):
        while (question := api(f"tests/{test_id}/question/{alias}"))["pair"]:
            api(f"tests/{test_id}/vote", {"pair": question["pair"], "answer": sorted(question["pair"])[0], "alias": alias})

    def test_story_votes_export(self):
        """A story becomes pictures, two people and a model vote, the export restores everything."""
        test_id = api("tests", {"name": "Flow", "focus": "models", "models": self.models, "prompts": ["story-harbour"], "writers": ["detailed"], "looks": ["comic"], "views": ["wide"], "judges": ["scene"], "count": 2})["id"]
        wait(test_id, lambda state: not state["open"] and not state["voters"][-1]["left"])
        self.assertTrue(any("A wide shot from far away" in question for question in Fake.questions if isinstance(question, str)))
        self.assertTrue(any(job["prompt"].startswith("Comic book panel") for job in Fake.jobs.values()))
        for motif in api(f"tests/{test_id}/result/scene")["motifs"]:  # marks named in both orders, a note for each picture
            self.assertEqual([(card["marks"], card["note"] in ("first", "second")) for card in motif["places"]], [(["Wrong style"], True)] * 2)
        self.vote(test_id, "Ann")
        self.vote(test_id, "Bob")
        self.assertEqual([voter["name"] for voter in api(f"tests/{test_id}")["voters"]], ["Ann", "Bob", "Faithful to the scene"])
        archive = api(f"tests/{test_id}/export/results/pictures")
        self.assertNotIn(b"secret", archive)
        copy = api("import", archive, "application/zip")
        self.assertEqual((copy["missing"], copy["warnings"]), (0, []))
        for view in ("@humans", "@judges", "@all:2,scene=0.5"):
            self.assertEqual(api(f"tests/{copy['id']}/result/{view}")["rows"], api(f"tests/{test_id}/result/{view}")["rows"])

    def test_remarks_stay_with_the_picture(self):
        """Marks and notes survive undo and voting anew, show up in other tests and in the export; own marks replace the built-in ones."""
        form = {"focus": "models", "models": self.models, "prompts": [{"name": "Cup", "shape": "wide", "text": "a cup"}], "count": 1}
        first, second = (api("tests", {**form, **extra})["id"] for extra in ({"marks": ["Blurry"], "default_marks": False}, {}))
        for test_id in (first, second):
            wait(test_id, lambda state: not state["open"])
        question = api(f"tests/{first}/question/Eve")
        key, other = question["pair"]
        self.assertEqual(question["known_marks"], ["Blurry"])
        self.assertEqual(api(f"tests/{first}/marks", {"mark": "Too dark"}), {"mark": "Too dark"})
        api(f"tests/{first}/remark", {"alias": "Eve", "marks": {key: ["Too dark"]}, "notes": {key: "crooked"}})
        self.assertEqual(api(f"tests/{first}/remark", {"alias": "Eve", "notes": {"nothing": "x"}})[0], 400)
        api(f"tests/{first}/vote", {"alias": "Eve", "pair": [key, other], "answer": "tie", "note": "about both"})
        shown = lambda test_id: [api(f"tests/{test_id}/question/Eve")[field][key] for field in ("marks", "notes")]
        for path in ("undo", "reset"):
            api(f"tests/{first}/{path}", {"alias": "Eve"})
            self.assertEqual(shown(first), [["Too dark"], "crooked"])
        self.assertEqual(shown(second), [["Too dark"], "crooked"])
        self.assertIn("Extra person", api(f"tests/{second}/question/Eve")["known_marks"])
        self.assertEqual(api(f"tests/{first}/question/Ann")["notes"][key], "")
        api(f"tests/{first}/vote", {"alias": "Eve", "pair": [key, other], "answer": "tie"})
        archive = api(f"tests/{first}/export/results/pictures")
        api(f"tests/{first}/remark", {"alias": "Eve", "marks": {key: []}, "notes": {key: ""}})
        copy = api("import", archive, "application/zip")["id"]
        self.assertEqual(api(f"tests/{copy}/result")["faults"][0]["marks"], {"Too dark": 1})
        self.assertEqual(api(f"tests/{copy}/configuration")["marks"], ["Blurry", "Too dark"])

    def test_stars(self):
        """Stars are optional, stay with the picture and count apart from the duels; 0 takes a picture out of the comparison."""
        form = {"focus": "models", "models": self.models, "prompts": [{"name": "Jug", "shape": "wide", "text": "a jug"}], "count": 1}
        test_id = api("tests", form)["id"]
        wait(test_id, lambda state: not state["open"])
        key, other = api(f"tests/{test_id}/question/Zoe")["pair"]
        for wrong in ({key: 6}, {key: True}, {key: "3"}, {"../x": 3}, [3]):
            self.assertEqual(api("stars", {"alias": "Zoe", "stars": wrong})[0], 400)
        api(f"tests/{test_id}/remark", {"alias": "Zoe", "stars": {key: 4}})
        self.assertEqual(api(f"tests/{test_id}/question/Zoe")["stars"], {key: 4, other: None})
        rows = api(f"tests/{test_id}/result")["rows"]
        self.assertEqual(sorted((row["rated"], row["stars"], row["duels"]) for row in rows if not row["group"]), [(1, 4, 0)])
        self.assertEqual((api("statistics", {})["rated"], [row["key"] for row in api("cache/search", {"stars": "4", "text": "jug"})["pictures"]]), (1, [key]))
        # both unusable = 0 stars for both, taken back together
        api(f"tests/{test_id}/vote", {"alias": "Zoe", "pair": [key, other], "answer": "unusable"})
        self.assertEqual({said["stars"] for picture in (key, other) for said in api(f"cache/{picture}")["remarks"]}, {0})
        self.assertEqual(api(f"tests/{test_id}/undo", {"alias": "Zoe"})["stars"], {key: None, other: None})
        # a single unusable picture has no opponent any more, until it gets stars again
        api("stars", {"alias": "Zoe", "stars": {key: 0}})
        self.assertIsNone(api(f"tests/{test_id}/question/Zoe")["pair"])
        archive = api(f"tests/{test_id}/export/results/pictures")
        api("stars", {"alias": "Zoe", "stars": {key: 2, other: 5}})
        self.assertEqual(set(api(f"tests/{test_id}/question/Zoe")["pair"]), {key, other})
        self.assertIsNotNone(api("import", archive, "application/zip")["id"])
        self.assertEqual({said["stars"] for said in api(f"cache/{key}")["remarks"]}, {2})
        # a judge gives stars with every comparison
        api(f"tests/{test_id}/judges", {"judges": ["scene"]})
        wait(test_id, lambda state: not state["voters"][-1]["left"])
        self.assertEqual({row["stars"] for row in api(f"tests/{test_id}/result/@judges")["rows"]}, {3.5})

    def test_redo_and_finish(self):
        """One picture is painted again with another seed and keeps its place, also in copies and imports; a finished test rests until it is opened again."""
        story = {"name": "Kite", "shape": "wide", "story": "A kite is stuck in a tree."}
        test_id = api("tests", {"focus": "models", "models": self.models, "prompts": [story], "writers": ["detailed"], "count": 2})["id"]
        wait(test_id, lambda state: not state["open"])
        self.vote(test_id, "Ann")
        before = {card["key"]: card for motif in api(f"tests/{test_id}/result")["motifs"] for card in motif["places"]}
        key = api(f"tests/{test_id}/result")["motifs"][0]["places"][0]["key"]
        self.assertGreater(api(f"tests/{test_id}/redo", {"picture": key})["seed"], 2)
        self.assertEqual(api(f"tests/{test_id}/redo", {"picture": key})[0], 400)
        wait(test_id, lambda state: not state["open"])
        question, result = api(f"tests/{test_id}/question/Ann"), api(f"tests/{test_id}/result")
        new, = set(question["pair"]) - before.keys()
        self.assertEqual((question["left"], result["redone"], len(result["motifs"])), (1, {before[key]["names"][0]: 1}, 2))
        api(f"tests/{test_id}/finish", {})
        copy = api("import", api(f"tests/{test_id}/export/results/pictures"), "application/zip")
        self.assertEqual((copy["missing"], api(f"tests/{copy['id']}")["state"]), (0, "finished"))
        self.assertIn(new, api(f"tests/{copy['id']}/question/Ann")["pair"])
        api(f"tests/{test_id}/redo", {"picture": new})  # there is something to do again
        self.assertEqual(wait(test_id, lambda state: not state["open"])["state"], "running")
        self.assertEqual(api(f"tests/{test_id}/result")["redone"], {before[key]["names"][0]: 2})
        api(f"tests/{test_id}/finish", {})
        self.assertEqual(api(f"tests/{test_id}")["state"], "finished")
        api(f"tests/{test_id}/resume", {})
        self.assertEqual(api(f"tests/{test_id}")["state"], "running")

    def test_chosen_pictures(self):
        """Pictures of two tests meet in a new one without being painted again; it can be judged, exported and imported."""
        story = {"name": "Mill", "shape": "wide", "story": "A mill stands beside the river."}
        keys = []
        for writer in ("detailed", "plain"):
            test_id = api("tests", {"models": self.models[:1], "prompts": [story], "writers": [writer], "count": 2})["id"]
            wait(test_id, lambda state: not state["open"])
            keys.append([card["key"] for motif in api(f"tests/{test_id}/result")["motifs"] for card in motif["others"]])
        jobs = len(Fake.jobs)
        described = api("selection", {"keys": [*keys[0], "gone"]})["pictures"]
        self.assertEqual([(picture["motif"], picture["labels"]["Sprachmodell"]) for picture in described], [("Mill", "demo")] * 2)
        chosen = [{"key": key, "contestant": name} for name, some in zip(("Detailed", "Plain"), keys, strict=True) for key in some]
        self.assertEqual(api("plan", {"pictures": chosen}), {"heats": 2, "alone": 0, "duels": 2})
        self.assertEqual(api("plan", {"pictures": chosen[:3]})["alone"], 1)
        for wrong in ([chosen[0]], [chosen[0], chosen[0]], [chosen[0], {"key": "../x"}], [chosen[0], {**chosen[2], "motif": "Other"}]):
            self.assertEqual(api("tests", {"pictures": wrong})[0], 400)
        test_id = api("tests", {"name": "Own", "pictures": chosen, "judges": ["scene"]})["id"]
        state = wait(test_id, lambda state: not state["voters"][-1]["left"])
        self.assertEqual((state["open"], state["contestants"], state["focus"], len(Fake.jobs)), (0, ["Detailed", "Plain"], "own", jobs))
        self.assertIn(story["story"], api(f"tests/{test_id}/question/Ann")["text"])
        self.vote(test_id, "Ann")
        self.assertEqual({row["name"] for row in api(f"tests/{test_id}/result")["rows"]}, {"Detailed", "Plain"})
        self.assertEqual(api(f"tests/{test_id}/restart", {})[0], 400)
        total = api("statistics", {"tests": "own"})  # the pictures still know which instruction they come from
        self.assertEqual([(table["kind"], table["duels"], {row["name"] for row in table["rows"]}) for table in total["kinds"]], [("writers", 2, {"Detailed rules", "No rules"})])
        self.assertEqual((total["pictures"], api("statistics", {"tests": "no such test"})["duels"]), (4, 0))
        copy = api("import", api(f"tests/{test_id}/export/results/pictures"), "application/zip")
        self.assertEqual((copy["missing"], api(f"tests/{copy['id']}/result")["rows"]), (0, api(f"tests/{test_id}/result")["rows"]))
        api(f"tests/{test_id}/redo", {"picture": keys[0][0]})
        wait(test_id, lambda state: not state["open"])
        self.assertEqual(api(f"tests/{test_id}/result")["redone"], {"Detailed": 1})

    def test_models_are_loaded_once(self):
        """All texts, one language model after the other, then all pictures, then the judges; each is unloaded before the next."""
        stories = [{"name": name, "shape": "wide", "story": f"{name} walks along the shore."} for name in ("Ada", "Bea", "Cleo")]
        form = {"focus": "llms", "models": self.models, "prompts": stories, "writers": ["detailed"], "count": 1, "judges": ["overall", "scene"]}
        runs = {}
        for order in ("parallel", "auto"):
            Fake.events.clear()
            names = ("one", "two") if order == "auto" else ("one", "far")
            test_id = api("tests", {**form, "order": order, "prompts": [{**story, "story": story["story"] + order} for story in stories], "llms": [{"connection": self.connection, "model": name} for name in names]})["id"]
            wait(test_id, lambda state: not state["open"] and not any(voter["left"] for voter in state["voters"] if not voter["human"]))
            time.sleep(0.5)  # the last model is unloaded after the last vote
            runs[order] = [kind for kind, _ in itertools.groupby(Fake.events)]
        if runs["auto"][0][0] == "unload":  # the model an earlier test loaded
            runs["auto"].pop(0)
        self.assertEqual(runs["auto"], [("load", "one"), ("text", "one"), ("unload", "one"), ("load", "two"), ("text", "two"), ("unload", "two"), ("picture", "demo"), ("load", "demo"), ("judge", "demo"), ("unload", "demo")])
        self.assertFalse({("unload", "one"), ("unload", "far")} & set(runs["parallel"]))
        self.assertEqual(api("tests", {**form, "order": "x"})[0], 400)

    def test_refusal_is_not_painted(self):
        story = {"name": "No", "shape": "wide", "story": "REFUSE this"}
        test_id = api("tests", {"models": self.models, "prompts": [story], "writers": ["detailed"], "count": 1})["id"]
        state = wait(test_id, lambda state: state["failed"])
        self.assertIn("I would rather not", state["failures"][0]["reason"])

    def test_keys_stay_private(self):
        self.assertEqual(api("library")["connections"][0]["key"], "")
        self.assertEqual(oct((self.folder / "data/custom.json").stat().st_mode)[-3:], "600")

    def test_foreign_pages_are_refused(self):
        request = urllib.request.Request(f"http://127.0.0.1:{PORT}/api/library", headers={"Host": "evil.example"})
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request)
        self.assertEqual(caught.exception.code, 403)
        caught.exception.close()

    def test_self_check(self):
        self.assertEqual(subprocess.run([sys.executable, str(APP / "app.py"), "--check"], capture_output=True, text=True).stdout.strip(), "ok")


if __name__ == "__main__":
    unittest.main()
