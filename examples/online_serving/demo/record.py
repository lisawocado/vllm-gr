# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Save a model's real answers, so that the page also works where no model runs.

Takes the options of ``server.py`` and writes ``recorded/`` next to the page. Any web server
can then show this folder, for example ``python -m http.server``. The page offers only steps
that have a saved answer: it never guesses one.
"""

import argparse
import datetime
import json
from collections.abc import Iterator, Sequence
from itertools import product
from pathlib import Path
from typing import Any

import regex as re

from examples.online_serving.demo.recommender import Recommender
from examples.online_serving.demo.server import PAGE, Demo, build

KEEP = 20  # answers saved for each history: ten to show, and more for those that get hidden


def histories(model: Recommender, picks: int) -> Iterator[tuple[int, ...]]:
    """All ways to pick up to ``picks`` products from the shelf, then each example with its
    shorter starts, with one product removed, and with two neighbours swapped.
    """
    for n in range(1, picks + 1):
        yield from product(model.shelf, repeat=n)
    for example in model.examples:
        h = tuple(example["history"])
        yield from (h[:n] for n in range(1, len(h) + 1))
        yield from (h[:i] + h[i + 1 :] for i in range(len(h)))
        yield from (h[:i] + (h[i + 1], h[i]) + h[i + 2 :] for i in range(len(h) - 1))


def record(demo: Demo, picks: int, gpu: str) -> dict[str, Any]:
    """What the page needs: ``describe()`` for the items that appear, and the answers."""
    asked = [h[-demo.model.max_history :] for h in dict.fromkeys(histories(demo.model, picks)) if h]
    answers = {}
    for done, history in enumerate(dict.fromkeys(asked), start=1):
        answer: dict[str, Any] = {}
        for mode in demo.backends:
            got = demo.recommend(list(history), mode)
            answer["request"] = got["request"]
            answer[mode] = {"candidates": got["candidates"][:KEEP], "ms": got["ms"]}
        answers[history] = answer
        if done % 100 == 0:
            print(f"{done} histories", flush=True)

    store = demo.describe()
    used = {i for h in answers for i in h} | {e["next"] for e in store["examples"]}
    for answer in answers.values():
        for mode in demo.backends:
            used |= {c for c in answer[mode]["candidates"] if isinstance(c, int)}
    codes = {store["items"][i]["code"] for i in used}
    kept = [i for i, item in enumerate(store["items"]) if item["code"] in codes]
    new = {old: i for i, old in enumerate(kept)}  # positions among the items that are kept
    for answer in answers.values():
        for mode in demo.backends:
            answer[mode]["candidates"] = [new.get(c, c) for c in answer[mode]["candidates"]]
    return store | {
        "items": [store["items"][i] for i in kept],
        "shelf": [new[i] for i in store["shelf"] if i in new],
        "examples": [
            {"history": [new[i] for i in e["history"]], "next": new[e["next"]]}
            for e in store["examples"]
        ],
        "recorded": {"date": datetime.date.today().isoformat(), "gpu": gpu},
        "answers": {" ".join(str(new[i]) for i in h): a for h, a in answers.items()},
    }


def save(folder: Path, recording: dict[str, Any]) -> Path:
    """Write the recording and add it to the folder's list, next to those of other stores."""
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{recording['name']}: {recording['store']}"
    path = folder / (re.sub(r"\W+", "-", name).strip("-").lower() + ".json")
    path.write_text(json.dumps(recording, separators=(",", ":")), encoding="utf-8")
    index = folder / "index.json"
    files = json.loads(index.read_text(encoding="utf-8")) if index.exists() else []
    files = [f for f in files if f["file"] != path.name] + [{"name": name, "file": path.name}]
    index.write_text(json.dumps(files), encoding="utf-8")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], add_help=False)
    parser.add_argument("--out", type=Path, default=PAGE.with_name("recorded"))
    parser.add_argument("--gpu", required=True, help='what the servers run on, as in "one L4"')
    parser.add_argument("--picks", type=int, default=3, help="products to pick from the shelf")
    demo, args = build(parser, argv)
    path = save(args.out, record(demo, args.picks, args.gpu))
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
