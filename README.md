# picture-blind-test

Find out which image model, prompt, style, perspective or language model really works better: the app generates pictures through [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), shows them in pairs **without telling you what made them**, and turns your choices into a ranking you can follow down to every single duel.

- **One question per test.** Compare image models and LoRAs, wordings of a prompt, styles, perspectives, instructions for a language model, or language models. Within a duel only that one thing differs. "Everything against everything" is there, too.
- **Stories or finished prompts.** A language model can turn the text of a story into the image prompt; which instruction or model does that best is just another test.
- **Several judges.** Any number of people (by alias), plus models that can read pictures. Results separate or combined, with a weight for each judge. Judges can be added to finished tests.
- **Honest results.** Direct duels with a sign test, a 95 % range for the share of won duels, and tables that show whether the best choice depends on something else ("instruction A is better with model X, B with Y").
- **Nothing twice.** Pictures are cached by their exact settings. A new test can compete with the pictures of an old one.
- **Reproducible.** Export a test as ZIP with all settings, seeds, texts and the exact orders, optionally with results and pictures, and import it elsewhere.
- **Small.** Python standard library plus Pillow, one HTML page, no build step, no database.

The user interface is in **German**; built-in examples, code and API are in English.

## Requirements

- `sd-server` of stable-diffusion.cpp with its native API (`/sdcpp/v1/img_gen`) and recipes in the model folder
- Python 3.12 or newer with Pillow, or Podman/Docker
- optional: any OpenAI-compatible endpoint for language models and judges (Ollama, llama.cpp, LiteLLM, ...)

Models are not included. The app reads two things from the model folder of `sd-server`:

```
models/
  recipes/<name>.json     which weights belong together, with their defaults
  loras/*.safetensors     only the file names, for the form
```

A recipe:

```json
{
  "schema_version": 1, "id": "krea2", "name": "Krea 2 Turbo", "size_multiple": 16,
  "slots": [{"id": "diffusion_model", "required": true}, {"id": "llm", "required": true}, {"id": "vae", "required": true}],
  "models": {"diffusion_model": "diffusion_models/<file>", "llm": "text_encoders/<file>", "vae": "vae/<file>"},
  "defaults": {"sampling_method": "euler", "width": 1024, "height": 1024, "cfg_scale": 1, "steps": 8}
}
```

The built-in model presets are examples for recipes named `krea2`, `moss`, `flux3`, `h3` and `flux2-sprite`. With other names, create your own presets on the page ("Eigenes Modell-Preset anlegen").

## Start

```bash
pip install Pillow          # better inside a virtual environment
BLINDTEST_MODELS=/path/to/models BLINDTEST_SERVER=http://127.0.0.1:8011 python3 app/app.py
```

or in a container:

```bash
BLINDTEST_MODELS=/path/to/models podman-compose up -d      # or: docker compose up -d
```

Then open <http://127.0.0.1:8013>. `contrib/` has a Podman Quadlet for systemd.

Paths belong into `~/.config/blind-test/config.env` (template: `contrib/config.env`). The Quadlet reads it by itself, the other ways like this:

```bash
podman-compose --env-file ~/.config/blind-test/config.env up -d
set -a; . ~/.config/blind-test/config.env; set +a; python3 app/app.py
```

| Variable | Default | Meaning |
|---|---|---|
| `BLINDTEST_SERVER` | `http://127.0.0.1:8011` | address of `sd-server` |
| `BLINDTEST_MODELS` | `./models` | its model folder, only read |
| `BLINDTEST_DATA` | `./data` | pictures, texts, tests, votes, own presets |
| `BLINDTEST_LIBRARY` | `app/library.json` | built-in motifs, styles, instructions and marks; a copy with your own collection |
| `BLINDTEST_PORT` | `8013` | port of the page |
| `BLINDTEST_BIND` | `127.0.0.1` | address to listen on |
| `BLINDTEST_HOSTS` | empty | further host names the page may be opened with, e.g. `box`; a container has to publish the same port it listens on |

**There is no login.** Whoever reaches the port can use the stored API keys. Keep it on `127.0.0.1`, or put a proxy with authentication in front. Keys are stored in `data/custom.json` (mode 0600) and never sent to the page or into an export; name and address of a connection are part of an export.

An optional `app/server.json` describes your image server: `{"hint": "Start it with ...", "idle_seconds": 120, "image": "...", "files": [{"dest": "vae/x.safetensors", "url": "...", "sha256": "..."}]}`. The page shows `hint` when the server cannot be reached; `idle_seconds` is the server's `--weight-residency-ttl`, a local language model waits that long after the last picture until the card is free; `image` and the files a test uses go into its export, so that it names exactly what painted the pictures.

## How a test works

1. Choose what to compare, the contestants, the motifs and what stays the same.
2. Missing texts and pictures are made in the background, model by model. With several repetitions only the seed changes.
   Models that run on this machine take turns on the graphics card: all texts, one language model after the other, then all pictures, then the judges. Before a change the app unloads what it loaded (Ollama, llama-server in router mode). Language models elsewhere, also Ollama's cloud models, work at the same time as the image models. A local model behind a gateway cannot be recognised: choose "immer" (always) in the test, or `"order": "steps"`.
3. All contestants of a motif form a round. Pairs are asked until the best three are known; undecided pairs share their points (3, 2, 1).
4. Every picture can get marks ("Extra person", "Wrong action", ...) and a note. They belong to the person and the picture: stored at once, there again in other tests and after voting anew. Only the note about a comparison goes with the vote. A test can have marks of its own, also added while voting, with or without the built-in ones; they are part of its export.
   Stars are optional and rate a picture on its own, independent of any comparison: 1 to 5, and 0 for unusable. They can be given while voting, in the result and in the picture viewer, and belong to the person and the picture like the marks. A picture with 0 stars takes no further part in the comparisons of that person; "Beide unbrauchbar" gives both pictures 0 stars. Judge models give stars, too (the mean of all their looks). The result and the statistics show the mean of each contestant, the picture page can filter by them.
   A picture that went wrong can be painted again ("Neu malen": while voting, in the result and in the picture viewer) with the same prompt and the next free seed. Votes on the old one no longer count in this test, and the result says how often that was done for each contestant.
   "Abschließen" ends a test early: nothing more is painted, judged or asked, what there is counts. "Wieder öffnen" takes it back.
5. Judge models see every pair twice with swapped sides. If they contradict themselves, it counts as a tie. They use the marks of the test and write a note about each picture, too; only marks they set both times are kept. They never see what people marked or wrote.

A test can also be made of pictures that exist already, from any tests: mark them on the page "Bilder" or in a result ("Für eigenen Test vormerken"), then name the contestants under "Eigener Test", for example after the language model. Pictures with the same motif form a round; several of one contestant are sorted by seed and take part one after the other. Nothing has to be painted. Everything else about the pictures may differ, so such a test shows which ones are better, not necessarily why.

The page "Statistik" answers what is best over all tests: base model, image model with LoRAs and settings, language model for image prompts, instruction, style, perspective, and which judge decides like the people. A duel counts for one of these only if the two pictures differ in nothing else. The strength (Bradley-Terry) is the estimated chance to win against an average opponent and considers how strong the opponents were; contestants with fewer than 10 duels get no rank. It can be limited to one voter and to tests with certain words in their name.

Style and perspective are chosen in the test, not in the motif: a prompt with `{style}` or a story works with all of them. Instructions for language models may use `{story}`, `{people}`, `{background}`, `{style}`, `{view}`, `{view_short}` and `{hints}`. If a language model refuses or asks back instead of writing a prompt, that is shown as the reason and nothing is painted.

Every instruction carries one fixed rule: nudity or sexual content only with people who are clearly adults. The app adds it if it is missing.

## API

The page uses the same JSON API that other programs can use (`Content-Type: application/json`, local only). Wherever ids are expected, a complete preset works, too.

```bash
curl -s http://127.0.0.1:8013/api/tests -H 'Content-Type: application/json' -d '{
  "name": "wording of the lab scene", "focus": "prompts", "models": ["krea2"], "count": 3,
  "prompts": [{"name": "Lab", "shape": "wide", "de": "A scientist holds a green vial up to the light",
               "variants": {"old": "A man in a lab coat ...", "new": "A tall man with grey hair ..."}}]}'
```

| Call | Purpose |
|---|---|
| `GET /api/library` | all presets with their ids, recipes, LoRAs |
| `POST /api/plan`, `POST /api/tests` | estimate / start a test: `focus`, `models`, `prompts`, `looks`, `views`, `writers`, `llms`, `judges`, `count`, `text_per_seed`, `order` (`auto`, `steps`, `parallel`), `marks` (own ones), `default_marks` (false = without the built-in ones), `against` |
| `POST /api/tests` (also `/api/plan`) with `pictures` | a test of existing pictures: `{"name": "...", "pictures": [{"key": "<key>", "contestant": "Model A", "motif": "Harbour"}, ...], "judges": []}`; keys are in the result of a test (`motifs[].places`, `others`) and in `POST /api/cache/search` |
| `POST /api/selection` | motif and possible contestant names of pictures: `{"keys": ["<key>"]}` |
| `GET /api/tests`, `GET /api/tests/<id>` | progress; done when `open` is 0 and `left` is 0 for all `voters` |
| `GET /api/tests/<id>/result[/<view>]` | `@humans` (default), `@judges`, `@all:2,scene=0.5` (people weigh 2, judge `scene` 0.5) or the id of one voter |
| `POST /api/statistics` | rankings over all tests: `{"view": "@humans", "tests": "harbour"}`, both optional; `tests` = words in the names of the tests |
| `GET /api/tests/<id>/question/<alias>`, `POST .../vote`, `.../undo` | vote as a person |
| `POST /api/tests/<id>/remark` | keep marks and notes without a vote: `{"alias": "", "marks": {"<picture>": ["Extra person"]}, "notes": {"<picture>": "..."}, "stars": {"<picture>": 4}}` |
| `POST /api/stars` | stars for any pictures, also outside of tests: `{"alias": "", "stars": {"<picture>": 4}}`; 0 = unusable, null = none |
| `POST /api/tests/<id>/marks` | one more mark for a test: `{"mark": "Blurry face"}` |
| `POST /api/tests/<id>/judges` | other judge models, also for a finished test |
| `POST /api/tests/<id>/redo` | paint one picture again with another seed: `{"picture": "<key>"}` |
| `POST /api/tests/<id>/pause`, `resume`, `finish`, `restart`, `refresh`, `reset`, `update`, `delete` | control a test |
| `GET /api/tests/<id>/export[/results][/pictures]`, `POST /api/import` | ZIP file (`application/zip`) |
| `POST /api/cache/search`, `POST /api/cache/delete` | look through and clean up the pictures |

`focus` is one of `models`, `prompts`, `looks`, `views`, `writers`, `llms`, or empty. The field `de` of a motif is its description for the judges, in any language.

## Development

```bash
python3 app/app.py --check                  # self-check without any server
python3 -m unittest discover tests          # end to end with simulated servers
```

`store.py` files, `presets.py` presets and validation, `llm.py` language models, `testing.py` rounds, votes and results, `remarks.py` marks and notes about pictures, `workers.py` background jobs, `pictures.py` cache, `selection.py` tests of chosen pictures, `transfer.py` export and import, `app.py` web server, `index.html` the page, `library.json` built-in presets.

## Licence

MIT, see [LICENSE](LICENSE).
