"""Statistics over all tests: which image model, language model, instruction, style or perspective is the best one overall.

Every pair of pictures somebody voted on is a duel. It tells something about language models only if nothing else differs
between the two pictures, and so on for every kind, see KINDS. The strength comes from a Bradley-Terry model, which takes into
account how strong the opponents were: 50 = average, 70 = would win 70 % of the duels against an average opponent."""
import collections
import math
import statistics

import llm
import testing
from presets import text_field
from remarks import is_human
from selection import sources
from store import DATA, fingerprint, read_json, text_path
from testing import Voter, Votes

# kind -> (title, trait that identifies a contestant, traits that may differ in a duel about it, what its time means)
KINDS = {
    "bases": ("Basismodell", "base", {"base", "model"}, "painting"),
    "models": ("Bildmodell mit LoRAs und Einstellungen", "model", {"base", "model"}, "painting"),
    "llms": ("Sprachmodell für Bildprompts", "llm", {"llm", "extra"}, "writing"),
    "writers": ("Anweisung für Bildprompts", "instruction", {"instruction"}, None),
    "looks": ("Stil", "look", {"look"}, None),
    "views": ("Perspektive", "view", {"view"}, None),
}
FEW = 10  # duels a contestant needs to take part in the ranking


def traits(test, image):
    """What a picture was made of: trait -> identity; and how people call it: trait -> name."""
    model, prompt, names, writer = image["model"], image["prompt"], image["names"], image["writer"] or {}
    recipe, story = test["recipes"][model["base"]], "story" in prompt
    known = {
        "base": (recipe["models"].get("diffusion_model") or model["base"], recipe.get("name") or model["base"]),
        "model": (fingerprint([testing.settings_id(model), model.get("cfg"), model["prefix"]]), names.get("models") or model["name"]),
        "llm": (writer.get("model") or names.get("llms"),) * 2,
        "extra": (fingerprint(writer.get("extra")), None),
        "instruction": (fingerprint(writer["template"]) if "template" in writer else names.get("writers"), names.get("writers") or writer.get("name")),
        "look": (llm.style_of(prompt, test) if story else prompt.get("look"), names.get("looks")),
        "view": (llm.view_of(prompt, test) if story else prompt.get("view"), names.get("views")),
        "variant": (names.get("prompts"), None),
        "scene": (testing.motif_content(prompt), None),
        "text": (image["text"], None),
    }
    return {trait: identity for trait, (identity, _) in known.items()}, {trait: name for trait, (_, name) in known.items()}


def differing(one, two):
    """The traits two pictures do not share. With the same prompt it does not matter how the prompt came about."""
    if one["text"] == two["text"]:
        return {trait for trait in ("base", "model") if one[trait] != two[trait]}
    return {trait for trait in one if trait != "text" and one[trait] != two[trait]}


def strengths(duels):
    """Bradley-Terry: (one, two, share of one: 1, 0.5 or 0) -> {contestant: (strength, its standard error)}, both as log odds.
    Everybody also has one tie against an average opponent, so that nobody becomes infinitely good or bad."""
    won, met = collections.Counter(), collections.defaultdict(collections.Counter)
    for one, two, share in duels:
        won[one] += share
        won[two] += 1 - share
        met[one][two] += 1
        met[two][one] += 1
    power = dict.fromkeys(met, 1.0)
    for _ in range(500):
        power = {name: (won[name] + 0.5) / (1 / (power[name] + 1) + sum(n / (power[name] + power[other]) for other, n in met[name].items())) for name in power}
    certainty = lambda name: power[name] / (power[name] + 1) ** 2 + sum(n * power[name] * power[other] / (power[name] + power[other]) ** 2 for other, n in met[name].items())
    return {name: (math.log(power[name]), 1 / math.sqrt(certainty(name))) for name in power}


def chance(odds):
    return round(100 / (1 + math.exp(-odds)))


def display_names(known):
    """[(identity, name), ...] of all pictures -> {identity: name}: the most common one, numbered if several contestants share it."""
    counted = collections.defaultdict(collections.Counter)
    for identity, name in known:
        counted[identity][name or ""] += 1
    names = {identity: next((name for name, _ in counts.most_common() if name), str(identity)[:60]) for identity, counts in counted.items()}
    shared = collections.defaultdict(list)
    for identity, name in names.items():
        shared[name].append(identity)
    return {identity: name if len(shared[name]) == 1 else f"{name} ({shared[name].index(identity) + 1}. Fassung)" for identity, name in names.items()}


def all_votes(tests):
    """One Voter for everybody who voted, with the votes of all tests. A pair that several tests share counts once."""
    voters = {}
    for test in tests:
        for voter, name in testing.voters_of(test):
            total = voters.setdefault(voter, Voter(voter, name, 1, Votes({}, {}, set(), {}, {}, {})))
            votes = testing.load_votes(test, voter)
            for mine, new in zip(total.votes, votes, strict=True):
                mine.update(new)
            voters[voter] = total._replace(name=name)
    return [voter for voter in voters.values() if voter.votes.lines or voter.votes.stars]


def seconds_of(key, image):
    """Measured times of one picture and its prompt; None if unknown."""
    made, text = read_json(f"{DATA}/cache/{key}.json", {}), read_json(text_path(image["source"]), {}) if image["source"] else {}
    return {"painting": made.get("seconds"), "writing": text.get("seconds")}


def kind_table(kind, votes, made, names, times, origin):
    """The ranking of one kind. made: picture -> traits, names: see display_names, origin: picture -> name of its test."""
    title, trait, allowed, clock = KINDS[kind]
    duels, tally = [], collections.defaultdict(collections.Counter)
    for pair, line in votes.lines.items():
        one, two = sorted(pair)
        mine, other = made[one], made[two]
        difference = differing(mine, other)
        if line["answer"] == "unusable" or trait not in difference or not difference <= allowed or None in (mine[trait], other[trait]):
            continue
        share = 0.5 if line["answer"] == "tie" else float(line["answer"] == one)
        duels.append((mine[trait], other[trait], share))
        for identity, points in ((mine[trait], share), (other[trait], 1 - share)):
            tally[identity]["won" if points == 1 else "tied" if points else "lost"] += 1
    rows, seen = [], collections.defaultdict(list)
    for key in made:
        seen[made[key][trait]].append(key)
    ranked = strengths(duels)
    for identity in {**ranked, **{made[key][trait]: None for key in votes.stars if made[key][trait]}}:
        (strength, error), given = ranked.get(identity, (None, None)), [votes.stars[key] for key in seen[identity] if key in votes.stars]
        pictures, marks = seen[identity], collections.Counter(mark for key in seen[identity] for mark in votes.marks.get(key, []))
        measured = [times[key][clock] for key in pictures if times[key][clock]] if clock else []
        rows.append({"id": identity, "name": names[identity], "strength": chance(strength) if identity in ranked else None, "range": [chance(strength - 1.96 * error), chance(strength + 1.96 * error)] if identity in ranked else None, "rated": len(given), "stars": round(statistics.mean(given), 1) if given else None, "few": tally[identity].total() < FEW,
                     **{result: tally[identity][result] for result in ("won", "lost", "tied")}, "pictures": len(pictures), "unusable": sum(key in votes.unusable for key in pictures), "marks": dict(marks.most_common(3)),
                     "seconds": round(statistics.median(measured), 1) if measured else None, "tests": sorted({origin[key] for key in pictures})})
    rows.sort(key=lambda row: (row["few"], row["strength"] is None, -ranked.get(row["id"], (0,))[0], row["name"]))
    leaders = [ranked[row["id"]] for row in rows if not row["few"]][:2]
    clear = len(leaders) == 2 and leaders[0][0] - leaders[1][0] > 1.96 * math.hypot(leaders[0][1], leaders[1][1])
    return {"kind": kind, "title": title, "clock": clock, "duels": len(duels), "clear": clear, "rows": [{**row, "id": None} for row in rows]}


def totals(data):
    """Everything for the page: {"view": see testing.choose_view, "tests": only tests with these words in their name}."""
    words = text_field(data, "tests", 200, required=False).casefold().split()
    tests = [test for test in testing.load_tests() if all(word in test["name"].casefold() for word in words)]
    voters, wanted = all_votes(tests), text_field(data, "view", 2000, required=False) or "@humans"
    gone = not wanted.startswith("@") and wanted not in {voter.id or "user" for voter in voters}
    votes = testing.pool([] if gone else testing.choose_view(voters, wanted))
    judged, found = {key for pair in votes.lines for key in pair} | votes.stars.keys(), sources()
    known = {key: traits(*source) for key, source in found.items()}
    names = {trait: display_names([(identity[trait], called[trait]) for identity, called in known.values() if identity[trait]]) for _, trait, *_ in KINDS.values()}
    made, origin, times = {key: known[key][0] for key in judged}, {key: found[key][0]["name"] for key in judged}, {key: seconds_of(key, found[key][1]) for key in judged}
    kinds = [table for kind, (_, trait, *_) in KINDS.items() if (table := kind_table(kind, votes, made, names[trait], times, origin))["duels"] or len(table["rows"]) > 1]
    agreement = [{**row, "range": testing.win_range(row["same"], row["common"] - row["same"])} for row in testing.agreement(voters) if row["common"]]
    return {"tests": sum(any(image["key"] in judged for image in testing.test_images(test)) for test in tests), "pictures": len(judged), "duels": len(votes.lines), "rated": len(votes.stars), "stars": round(statistics.mean(votes.stars.values()), 1) if votes.stars else None, "painting": round(sum(time["painting"] or 0 for time in times.values())),
            "voters": [{"id": voter.id, "name": voter.name, "human": is_human(voter.id), "votes": len(voter.votes.lines)} for voter in voters],
            "kinds": kinds, "agreement": sorted(agreement, key=lambda row: -row["same"] / row["common"])}
