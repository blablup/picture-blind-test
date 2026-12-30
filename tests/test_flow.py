"""End to end against a simulated image server and a simulated language model.

Run with: python3 -m unittest discover tests   (needs Pillow, no GPU, no model)
"""
import base64
import io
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
    jobs, questions = {}, []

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
            return self.answer({"id": str(len(self.jobs) - 1)})
        content = request["messages"][0]["content"]
        self.questions.append(content)
        refused = isinstance(content, str) and "REFUSE" in content
        text = "I would rather not." if refused else json.dumps({"prompt": "a quiet scene"} if isinstance(content, str) else {"winner": "A", "reason": "ok"})
        self.answer({"choices": [{"message": {"content": text}}]})

    def do_GET(self):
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
        self.vote(test_id, "Ann")
        self.vote(test_id, "Bob")
        self.assertEqual([voter["name"] for voter in api(f"tests/{test_id}")["voters"]], ["Ann", "Bob", "Faithful to the scene"])
        archive = api(f"tests/{test_id}/export/results/pictures")
        self.assertNotIn(b"secret", archive)
        copy = api("import", archive, "application/zip")
        self.assertEqual((copy["missing"], copy["warnings"]), (0, []))
        for view in ("@humans", "@judges", "@all:2,scene=0.5"):
            self.assertEqual(api(f"tests/{copy['id']}/result/{view}")["rows"], api(f"tests/{test_id}/result/{view}")["rows"])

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
