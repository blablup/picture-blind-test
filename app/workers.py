"""Background threads: write image prompts, generate pictures, let judge models vote."""
import base64
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

import llm
from store import APP, LOCK, cache_path, is_cached, read_json, text_path, write_file, write_json
from testing import TIMES, attempt_of, build_request, failure, load_tests, next_duel, settings_id, store_vote, test_images, update_test

SERVER = os.environ.get("BLINDTEST_SERVER", "http://127.0.0.1:8011")
FAILURES_UNTIL_PAUSE = 2  # after a lost GPU device every further job fails, too
RETRY_SECONDS = 10


class Worker(threading.Thread):
    """Does the open jobs of all running tests, one at a time."""

    def __init__(self):
        super().__init__(daemon=True)
        self.wake = threading.Event()
        self.current = None  # id of the test it is working for
        self.doing = ""  # the job in words
        self.offline = {}  # test id -> why its jobs have to wait
        self.blocked = {}  # test id -> time of the next try; other tests go on

    def run(self):
        while True:
            self.wake.clear()
            job = None
            try:
                job = self.next_job()
                if job is None:
                    self.wake.wait(RETRY_SECONDS if self.blocked else 60)
                    continue
                self.current, self.doing = job[0]["id"], self.describe(*job)
                self.work(*job)
                self.offline.pop(self.current, None)
                wake_all()  # a text allows pictures, a picture allows votes
            except OSError as error:  # not reachable or busy: the job stays open
                self.offline[self.current] = str(error)
                self.blocked[self.current] = time.time() + RETRY_SECONDS
            except Exception as error:  # keep the thread alive, show the reason on the page
                print(f"{type(self).__name__}: {error!r}", file=sys.stderr, flush=True)
                if job is None:
                    self.wake.wait(RETRY_SECONDS)
                else:
                    self.fail(*job, str(error)[:400])
            finally:
                self.current = None

    def running_tests(self):
        """Tests with work to do, without those that have to wait."""
        with LOCK:
            tests = {test["id"]: test for test in load_tests() if test["state"] == "running"}
        self.blocked = {test_id: until for test_id, until in self.blocked.items() if until > time.time()}
        self.offline = {test_id: reason for test_id, reason in self.offline.items() if test_id in tests}
        return [test for test_id, test in tests.items() if test_id not in self.blocked]


def note_error(test, key, message):
    """Remember a failed text or picture; several of them pause the test."""
    def change(stored):
        stored["errors"][key] = message
        if len(stored["errors"]) >= FAILURES_UNTIL_PAUSE:
            stored["state"] = "paused"
    update_test(test["id"], change)


class TextWorker(Worker):
    """Story -> image prompt."""

    def next_job(self):
        for test in self.running_tests():
            for image in test_images(test):
                if not image["text"] and not failure(test, image):
                    return test, image
        return None

    def work(self, test, image):
        writer = image["writer"]
        started = time.monotonic()
        text = llm.write_prompt(writer, image["prompt"], test)
        info = {"text": text, "writer": writer["name"], "model": writer["model"], "seconds": round(time.monotonic() - started, 1), "attempt": attempt_of(test, image["seed"]), "story": image["prompt"]["story"], "created": time.strftime("%Y-%m-%d %H:%M")}
        write_json(text_path(image["source"]), info)

    def describe(self, test, image):
        return f"{image['writer']['model']} schreibt den Bildprompt für „{image['prompt']['name']}“"

    def fail(self, test, image, message):
        note_error(test, image["source"], f"Aufbereitung mit {image['writer']['name']} ({image['writer']['model']}): {message}")


def call(path, body=None):
    """One request to sd-server. OSError = not reachable, RuntimeError = request refused."""
    request = urllib.request.Request(SERVER + path, json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read()[:300].decode(errors='replace')}") from error


def store_image(test, image, data, seconds):
    """The picture is written last: it marks the entry as complete."""
    info = {"model": image["model"]["name"], "prompt": image["prompt"]["name"], "made_for": test["name"], "settings": settings_id(image["model"]), "seconds": seconds, "server": read_json(f"{APP}/server.json", {}).get("image"),
            "request": build_request(image["model"], image["text"], image["prompt"]["shape"], image["seed"]), "created": time.strftime("%Y-%m-%d %H:%M")}
    write_json(cache_path(image["key"], "json"), info)
    write_file(cache_path(image["key"]), data)
    if seconds:
        TIMES[info["settings"]].append(seconds)


class ImageWorker(Worker):
    """Prompt -> picture."""

    def next_job(self):
        for test in self.running_tests():
            for image in test_images(test):
                if image["text"] and not failure(test, image) and not is_cached(image["key"]):
                    return test, image
        return None

    def work(self, test, image):
        job = call("/sdcpp/v1/img_gen", build_request(image["model"], image["text"], image["prompt"]["shape"], image["seed"]))
        state = self.wait_for(job["id"])
        if state["status"] != "completed":
            raise RuntimeError(json.dumps(state.get("error")) if state.get("error") else state["status"])
        seconds = round((state["completed"] - state["started"]) / 1000, 1)
        store_image(test, image, base64.b64decode(state["result"]["images"][0]["b64_json"]), seconds)

    def wait_for(self, job_id):
        doing = self.doing
        while True:
            time.sleep(1)
            try:
                state = call(f"/sdcpp/v1/jobs/{job_id}")
            except TimeoutError:
                continue  # busy loading weights
            except RuntimeError as error:
                raise OSError("Auftrag verloren, Bilddienst neu gestartet?") from error
            self.doing = doing + (" (in der Schlange, der Bilddienst malt gerade für jemand anderen)" if state["status"] == "pending" else "")
            if state["status"] in ("completed", "failed", "cancelled"):
                return state

    def describe(self, test, image):
        return f"{image['model']['name']} malt „{image['prompt']['name']}“, Seed {image['seed']}"

    def fail(self, test, image, message):
        note_error(test, image["key"], message)


class JudgeWorker(Worker):
    """Votes of the vision models, on the same kind of duels as the user."""

    def next_job(self):
        for test in self.running_tests():
            for judge in test["judges"]:
                if judge["id"] not in test["judge_errors"] and (duel := next_duel(test, judge["id"])):
                    return test, judge, duel
        return None

    def work(self, test, judge, duel):
        heat, _, pair, _ = duel
        entry = llm.judge_pair(judge, heat, test, pair)
        store_vote(test, judge["id"], entry)

    def describe(self, test, judge, duel):
        return f"{judge['name']} bewertet „{duel[0]['prompt']['name']}“"

    def fail(self, test, judge, _, message):
        """This judge stops until the test is resumed, everything else goes on."""
        update_test(test["id"], lambda stored: stored["judge_errors"].update({judge["id"]: message}))


WORKERS = {"text": TextWorker(), "image": ImageWorker(), "judge": JudgeWorker()}


def wake_all():
    for worker in WORKERS.values():
        worker.wake.set()


def retry_now():
    """After a change by the user nothing has to wait any longer."""
    for worker in WORKERS.values():
        worker.blocked = {}
    wake_all()


def start():
    for worker in WORKERS.values():
        worker.start()


def status():
    """What each worker is doing, for the overview."""
    return {"offline": {name: dict(worker.offline) for name, worker in WORKERS.items() if worker.offline}, "busy": {name: worker.current for name, worker in WORKERS.items() if worker.current},
            "doing": {name: worker.doing for name, worker in WORKERS.items() if worker.current}}
