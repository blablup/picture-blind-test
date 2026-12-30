"""Talking to OpenAI-compatible language models: write image prompts, compare two pictures."""
import base64
import io
import json
import re
import urllib.error
import urllib.parse
import urllib.request

from presets import load_library
from store import InputError, cache_path, fingerprint

TIMEOUT = 300
MAX_TOKENS = 8000  # room for models that think first
JUDGE_PIXELS = 1280


def connection(connection_id):
    found = next((c for c in load_library()["connections"] if c["id"] == connection_id), None)
    if not found:
        raise RuntimeError("Die Verbindung zum Sprachmodell wurde gelöscht.")
    return found


def api_base(url):
    """An address without a path means the usual one, so http://127.0.0.1:11434 works for Ollama."""
    return url if urllib.parse.urlsplit(url).path else url + "/v1"


def request(target, path, body=None):
    """One call. OSError = try again later (not reachable, busy), RuntimeError = refused."""
    call = urllib.request.Request(api_base(target["url"]) + path, json.dumps(body).encode() if body is not None else None,
                                  {"Content-Type": "application/json", "User-Agent": "picture-blind-test"})
    if target["key"]:  # must not follow a redirect to another host
        call.add_unredirected_header("Authorization", "Bearer " + target["key"])
    try:
        with urllib.request.urlopen(call, timeout=TIMEOUT) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        message = f"{target['name']}: HTTP {error.code} {error_text(error.read())}"
        raise (OSError if error.code in (408, 429, 502, 503, 504) else RuntimeError)(message) from error
    except ValueError as error:
        raise RuntimeError(f"{target['name']}: Antwort ist kein JSON.") from error


def error_text(body):
    """The message inside an error answer, shortened."""
    text = body.decode(errors="replace")
    try:
        text = json.loads(text)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        pass  # not the usual form: show it as it is
    return str(text)[:300]


def list_models(connection_id):
    """Names of the models an endpoint offers, for the forms."""
    try:
        return sorted(model["id"] for model in request(connection(connection_id), "/models")["data"])
    except (OSError, RuntimeError, KeyError, TypeError) as error:
        raise InputError(f"Modelle nicht abrufbar: {error}") from error


def chat(preset, content):
    """The answer text of a model."""
    body = {"model": preset["model"], "max_tokens": MAX_TOKENS, **preset["extra"], "messages": [{"role": "user", "content": content}]}
    answer = request(connection(preset["connection"]), "/chat/completions", body)
    try:
        text = answer["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(f"Unerwartete Antwort: {str(answer)[:200]}") from error
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Das Sprachmodell hat nichts geantwortet (Token-Grenze beim Nachdenken erreicht?).")
    return text.strip()


def fill(template, values):
    """Replace {name}; other braces, like those of a JSON example, stay as they are."""
    return re.sub(r"\{(\w+)\}", lambda match: values.get(match[1], match[0]), template)


def json_answer(text):
    """The JSON object in an answer, also between fences or prose; None if there is none."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        value = json.loads(match[0]) if match else None
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


# --- writer ------------------------------------------------------------------

def chosen(prompt, test, field):
    """Text and hints of the style ("look") or the perspective ("view") of a motif, else those every test starts with."""
    if prompt.get(field):
        return {"text": prompt[field], "hints": prompt.get(f"{field}_hints", "")}
    return test[f"default_{field}"]


def style_of(prompt, test):
    return chosen(prompt, test, "look")["text"]


def view_of(prompt, test):
    return chosen(prompt, test, "view")["text"]


def hints_of(prompt, test):
    """What style and perspective tell the language model, one line each."""
    hints = [chosen(prompt, test, field)["hints"] for field in ("view", "look")]
    return "\n".join(f"- {hint}" for hint in hints if hint)


def view_short(prompt, test):
    """Only what the view is, without the instructions how to write about it."""
    return view_of(prompt, test).split(". ")[0].rstrip(".").replace("[SCENE]", "the story") + "."


def drops_view(writer, prompt):
    """A writer that does not pass on a chosen perspective would make it look like a result."""
    return bool(prompt.get("view")) and not re.search(r"\{view(_short)?\}", writer["template"])


def writer_question(writer, prompt, test):
    block = {name: prompt.get(name) or "(not stated)" for name in ("people", "background")}
    return fill(writer["template"], {**block, "story": prompt["story"], "hints": hints_of(prompt, test), "style": style_of(prompt, test),
                                    "view": view_of(prompt, test), "view_short": view_short(prompt, test)})


def text_key(writer, prompt, seed, test):
    """Same key = same question. The seed counts the attempts, see attempt_of() in testing."""
    own = [test["salt"]] if "salt" in test else []  # an imported test brings its own texts
    return fingerprint([writer["connection"], writer["model"], writer["extra"], writer_question(writer, prompt, test), seed, *own])


def write_prompt(writer, prompt, test):
    """Let the model write; plain text is only accepted if the instruction does not ask for JSON. Otherwise it is a
    refusal or a question, which must not be painted."""
    answer = chat(writer, writer_question(writer, prompt, test))
    data = json_answer(answer)
    text = data.get("prompt") if data else None if '"prompt"' in writer["template"] else answer
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f"Das Sprachmodell hat keinen Bildprompt geschrieben, sondern geantwortet: {answer[:300]}")
    return " ".join(text.split())[:7000]


def finished(writer, prompt, test, text):
    """The prompt for the image model. A writer without {style} does not know the style: it is put in front here, so
    pictures in several styles can share one text."""
    return text if "{style}" in writer["template"] else f"{style_of(prompt, test)}\n{text}"


# --- judge -------------------------------------------------------------------

def small_jpeg(key, side):
    """A smaller copy of a picture without metadata."""
    from PIL import Image  # not needed for the self-check
    with Image.open(cache_path(key)) as image:
        small = image.convert("RGB")
    small.thumbnail((side, side))
    buffer = io.BytesIO()
    small.save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


def picture(key):
    """A picture as part of a message."""
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(small_jpeg(key, JUDGE_PIXELS)).decode()}}


def only(values, otherwise):
    """The value all pictures of a comparison have in common, else a remark."""
    return values.pop() if len(values) == 1 else otherwise


def task_text(heat, test):
    """What the pictures had to show, the same words for every contestant."""
    prompt, prompts = heat["prompt"], [image["prompt"] for images in heat["entries"].values() for image in images]
    parts = [prompt.get("story") or fill(prompt.get("text", ""), {"style": ""}).strip(), prompt["de"] and "text" not in prompt and f"Must be visible: {prompt['de']}"]
    parts += [f"{title}: {prompt[name]}" for name, title in (("people", "People"), ("background", "Background")) if prompt.get(name)]
    if "story" in prompt:
        parts.append("Perspective: " + only({view_short(p, test) for p in prompts}, "differs on purpose, no perspective is wrong."))
    parts.append(test.get("judge_question") and f"Question of this comparison: {test['judge_question']}")
    return "\n\n".join(filter(None, parts))


def task_style(heat, test):
    """The intended style; a finished prompt without {style} describes it itself."""
    styles = {style_of(image["prompt"], test) if "story" in image["prompt"] or image["prompt"].get("look") else "as the task describes it" for images in heat["entries"].values() for image in images}
    return only(styles, "differs on purpose, each picture has its own.")


def ask_judge(judge, heat, test, first, second):
    """One look at the pair in this order -> (key of the better picture, reason, key -> fault marks)."""
    known = load_library()["marks"]
    question = fill(judge["template"], {"task": task_text(heat, test), "style": task_style(heat, test), "marks": ", ".join(known)})
    content = [{"type": "text", "text": question}, {"type": "text", "text": "Picture A:"}, picture(first), {"type": "text", "text": "Picture B:"}, picture(second)]
    answer = chat(judge, content)
    data = json_answer(answer) or {}
    winner = str(data.get("winner", "")).strip().upper()
    if winner not in ("A", "B"):
        raise RuntimeError(f"Keine Entscheidung in der Antwort: {answer[:200]}")
    faults = {key: [mark for mark in known if mark in (data.get(name) or [])] for key, name in ((first, "faults_A"), (second, "faults_B"))}
    return (first if winner == "A" else second), str(data.get("reason", ""))[:400], faults


def judge_pair(judge, heat, test, pair):
    """Ask in both orders, because models tend to prefer one side. Different answers mean that
    it cannot tell: that counts as a tie. Only faults named both times are kept."""
    winner, reason, faults = ask_judge(judge, heat, test, *pair)
    again, other_reason, other_faults = ask_judge(judge, heat, test, *reversed(pair))
    marks = {key: [mark for mark in faults[key] if mark in other_faults[key]] for key in pair}
    sure = winner == again
    return {"pair": list(pair), "answer": winner if sure else "tie", "sure": sure, "marks": marks, "reason": reason if sure else f"Unsicher. {reason} / {other_reason}"}
