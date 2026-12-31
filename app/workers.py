"""Background threads: write image prompts, generate pictures, let judge models vote.

Loading a model takes longer than many a job. So each thread stays with the model it has loaded as long as that has something to
do, and whatever runs on this machine takes turns on the graphics card: first all texts, then all pictures, then all votes of
the judges, over all running tests. Before a turn the models of the one before are unloaded. Language models elsewhere work at
the same time as the image models. A test can change that with order: "steps" = every language model takes its turn (for a local
one behind a gateway, which cannot be recognised), "parallel" = none does."""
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
POLL_SECONDS = 0.25


class Card:
    """The graphics card. Everything here is read and written under the lock, or by the worker that has its turn."""
    lock = threading.RLock()
    user = None  # the worker that has its turn
    last_picture = 0  # when the image server finished its last job; it keeps its weights for a while
    language_models = {}  # llm_id -> preset, what this app loaded and did not unload yet

    @classmethod
    def unload_all_but(cls, wanted=None):
        for name in [name for name in cls.language_models if name != wanted]:
            llm.unload(cls.language_models.pop(name))


def llm_id(preset):
    return preset["connection"], preset["model"]


class Worker(threading.Thread):
    """Does the open jobs of all running tests, one at a time."""

    def __init__(self):
        super().__init__(daemon=True)
        self.wake = threading.Event()
        self.current = None  # id of the test it is working for
        self.doing = ""  # the job in words
        self.offline = {}  # test id -> why its jobs have to wait
        self.blocked = {}  # test id -> time of the next try; other tests go on
        self.loaded = None  # the model of the last job, see model_of()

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
                self.loaded = self.model_of(*job)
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
                if Card.user is self:
                    Card.user = None
                    wake_all()

    def next_job(self):
        """The first open job that may start now."""
        with LOCK:
            running = [test for test in load_tests() if test["state"] == "running"]
        self.blocked = {test_id: until for test_id, until in self.blocked.items() if until > time.time()}
        self.offline = {test_id: reason for test_id, reason in self.offline.items() if test_id in {test["id"] for test in running}}
        with Card.lock:
            job = next((job for job in self.all_jobs(running) if self.may_start(job, running)), None)
            if job is None and Card.language_models and not Card.user and not any(True for worker in WORKERS.values() for _ in worker.all_jobs(running)):
                Card.unload_all_but()  # nothing left to do: leave the card to others
            return job

    def all_jobs(self, running):
        """One open job per test and model, without tests that have to wait."""
        return (job for test in running if self.blocked.get(test["id"], 0) <= time.time() for job in self.open_jobs(test))

    def may_start(self, job, running):
        """Take the turn on the graphics card if the job needs it and nobody else is or should be there."""
        if not self.needs_card(*job):
            return True
        if Card.user or self.has_to_wait(running):
            return False
        Card.user = self
        return True


def note_error(test, key, message):
    """Remember a failed text or picture; several of them pause the test."""
    def change(stored):
        stored["errors"][key] = message
        if stored["state"] == "running" and len(stored["errors"]) >= FAILURES_UNTIL_PAUSE:
            stored["state"] = "paused"
    update_test(test["id"], change)


def takes_turns(test, preset):
    """Whether a language model must not run beside the image models."""
    order = test.get("order", "auto")
    return order == "steps" or order != "parallel" and llm.on_this_machine(preset)


class TextWorker(Worker):
    """Story -> image prompt."""

    def open_jobs(self, test):
        jobs = {}
        for image in test_images(test):
            if not image["text"] and not failure(test, image):
                jobs.setdefault(llm_id(image["writer"]), (test, image))
        return sorted(jobs.values(), key=lambda job: self.model_of(*job) != self.loaded)

    def model_of(self, test, image):
        return llm_id(image["writer"])

    def needs_card(self, test, image):
        return takes_turns(test, image["writer"])

    def has_to_wait(self, running):
        return False

    def work(self, test, image):
        writer = image["writer"]
        if Card.user is self:
            clear_card(self, writer)
        started = time.monotonic()
        text = llm.write_prompt(writer, image["prompt"], test)
        info = {"text": text, "writer": writer["name"], "model": writer["model"], "seconds": round(time.monotonic() - started, 1), "attempt": attempt_of(test, image["seed"]), "story": image["prompt"]["story"], "created": time.strftime("%Y-%m-%d %H:%M")}
        write_json(text_path(image["source"]), info)

    def describe(self, test, image):
        return f"{image['writer']['model']} schreibt den Bildprompt für „{image['prompt']['name']}“"

    def fail(self, test, image, message):
        note_error(test, image["source"], f"Aufbereitung mit {image['writer']['name']} ({image['writer']['model']}): {message}")


def clear_card(worker, preset):
    """Make room for a language model. The image server keeps its weights for some seconds after the last picture; a language
    model that does not fit beside them would run partly on the processor, and stay there."""
    Card.unload_all_but(llm_id(preset))
    left = Card.last_picture + read_json(f"{APP}/server.json", {}).get("idle_seconds", 0) - time.time()
    if Card.last_picture and left > 0:
        doing, worker.doing = worker.doing, "wartet, bis der Bilddienst die Grafikkarte freigibt"
        time.sleep(left + 2)
        worker.doing = doing
    Card.last_picture = 0
    if llm_id(preset) not in Card.language_models:
        doing, worker.doing = worker.doing, f"{preset['model']} wird geladen"
        llm.load(preset)
        Card.language_models[llm_id(preset)] = preset
        worker.doing = doing


def call(path, body=None):
    """One request to sd-server. OSError = not reachable, RuntimeError = request refused."""
    request = urllib.request.Request(SERVER + path, json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read()[:300].decode(errors='replace')}") from error


def reach_image_server():
    """OSError if it is not running."""
    try:
        call("/sdcpp/v1/models/status")
    except RuntimeError:
        pass  # an older version without this call, but it answers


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

    def open_jobs(self, test):
        """Weights first, then LoRA and steps: changing those is quicker."""
        images = [image for image in test_images(test) if image["text"] and not failure(test, image) and not is_cached(image["key"])]
        known = self.loaded or (None, None)
        best = min(images, key=lambda image: (image["model"]["base"] != known[0], settings_id(image["model"]) != known[1]), default=None)
        return [(test, best)] if best else []

    def model_of(self, test, image):
        return image["model"]["base"], settings_id(image["model"])

    def needs_card(self, test, image):
        return True

    def has_to_wait(self, running):
        return any(TEXT.needs_card(*job) for job in TEXT.all_jobs(running))

    def work(self, test, image):
        if Card.language_models:
            reach_image_server()  # else the language models stay for the judges
            Card.unload_all_but()
        try:
            self.paint(test, image)
        finally:
            Card.last_picture = time.time()

    def paint(self, test, image):
        job = call("/sdcpp/v1/img_gen", build_request(image["model"], image["text"], image["prompt"]["shape"], image["seed"]))
        state = self.wait_for(job["id"])
        if state["status"] != "completed":
            raise RuntimeError(json.dumps(state.get("error")) if state.get("error") else state["status"])
        seconds = round((state["completed"] - state["started"]) / 1000, 1)
        store_image(test, image, base64.b64decode(state["result"]["images"][0]["b64_json"]), seconds)

    def wait_for(self, job_id):
        doing = self.doing
        while True:
            time.sleep(POLL_SECONDS)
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

    def open_jobs(self, test):
        for judge in sorted(test["judges"], key=lambda judge: llm_id(judge) != self.loaded):
            if judge["id"] not in test["judge_errors"] and (duel := next_duel(test, judge["id"])):
                yield test, judge, duel

    def model_of(self, test, judge, duel):
        return llm_id(judge)

    def needs_card(self, test, judge, duel):
        return takes_turns(test, judge)

    def has_to_wait(self, running):
        return any(True for worker in (TEXT, IMAGE) for _ in worker.all_jobs(running))

    def work(self, test, judge, duel):
        heat, _, pair, _ = duel
        if Card.user is self:
            clear_card(self, judge)
        entry = llm.judge_pair(judge, heat, test, pair, together=Card.user is not self)
        store_vote(test, judge["id"], entry)

    def describe(self, test, judge, duel):
        return f"{judge['name']} bewertet „{duel[0]['prompt']['name']}“"

    def fail(self, test, judge, _, message):
        """This judge stops until the test is resumed, everything else goes on."""
        update_test(test["id"], lambda stored: stored["judge_errors"].update({judge["id"]: message}))


TEXT, IMAGE, JUDGE = TextWorker(), ImageWorker(), JudgeWorker()
WORKERS = {"text": TEXT, "image": IMAGE, "judge": JUDGE}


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
