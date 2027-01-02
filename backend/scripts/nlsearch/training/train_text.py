"""Train the matrix that moves a Vietnamese question closer to the pictures it describes.

    python -X utf8 backend/scripts/nlsearch/training/train_text.py

question vector q → unit(q + q·M). Only M (512 × 512) is trained; both CLIP models and every stored picture vector stay
as they are, so no video has to be processed again. Two goals, both without any test question (phrases.TEST):

  meaning   the Vietnamese sentence should lie where CLIP's own English text model puts its translation
  pictures  "xe tải" should score training trucks (MIO-TCD, UA-DETRAC, Khoa) above the other training pictures

The strength of each goal and of the pull towards M = 0 is chosen by leaving out one picture source at a time, together
with a quarter of the vehicle names: train on two sources, rank the pictures of the third with names never seen.
testsets.py is only measured at the end. Result: ../nlsearch_overlay/trained/text.npz and text_report.json here."""

from __future__ import annotations

import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]
import phrases  # noqa: E402
from embed import DATA  # noqa: E402
from testsets import OFF, annotator_a, truck3cam  # noqa: E402
from train_types import OUT, fold  # noqa: E402

STEPS, BATCH, SCALE = 300, 512, 100.0


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def average_precision(scores: np.ndarray, relevant: np.ndarray) -> float:
    hit = np.asarray(relevant)[np.argsort(-scores, kind="stable")]
    return float((np.cumsum(hit) / np.arange(1, len(hit) + 1))[hit].mean())


def pictures() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for name in ("miotcd", "detrac", "khoa"):
        with np.load(DATA / f"vectors_{name}.npz") as z:
            out[name] = z["v"], z["type"]
    return out


def name_of(sentence: str, kind: str) -> str:
    return max((n for n in phrases.KINDS[kind][0] if n in sentence), key=len, default="") if kind else sentence


def relevance(kinds: list[str], types: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(fits, known) per sentence and picture. "others" of UA-DETRAC and "truck" of Khoa are some truck, so they neither
    fit nor fail to fit a particular kind of truck."""
    fits = np.stack([np.isin(types, phrases.KINDS[k][1]) for k in kinds])
    known = np.stack([~np.isin(types, ("others", "truck")) | (k not in ("container truck", "semi-trailer truck")) for k in kinds])
    return fits, known


def train(data: dict, meaning: float, picture: float, decay: float) -> torch.Tensor:
    torch.manual_seed(363)
    m = torch.zeros(512, 512, requires_grad=True)
    optimiser = torch.optim.Adam([m], lr=1e-3)
    for _ in range(STEPS):
        loss = decay * m.square().sum()
        if meaning:
            pick = torch.randint(len(data["q"]), (BATCH,))
            q = unit(data["q"][pick] @ m + data["q"][pick])
            loss = loss + meaning * (torch.nn.functional.cross_entropy(q @ data["en"].T * SCALE / 2, data["en_of"][pick]) + 5 * (1 - (q * data["en"][data["en_of"][pick]]).sum(1)).mean())
        if picture:
            q = unit(data["pq"] @ m + data["pq"])
            pick = torch.randint(data["v"].shape[0], (BATCH,))
            fits, known = data["fits"][:, pick], data["known"][:, pick]
            logp = torch.log_softmax((q @ data["v"][pick].T * SCALE).masked_fill(~known, -1e9), dim=1)
            loss = loss + picture * -((logp * fits).sum(1) / fits.sum(1).clamp(min=1)).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return m.detach()


def main() -> None:
    torch.set_num_threads(4)
    with np.load(DATA / "prompts.npz") as z:
        p = {k: z[k] for k in z.files}
    kinds, texts = p["kind"].tolist(), p["text"].tolist()
    names = [name_of(t, k) for t, k in zip(texts, kinds, strict=True)]
    dev = np.array([bool(k) and fold(n) < 25 for n, k in zip(names, kinds, strict=True)])  # whole names are held out
    coloured = np.array([any(f" {c}" in t for c in phrases.COLOURS.values()) for t in texts])
    shots, seen = pictures(), np.array([bool(k) and bool(phrases.KINDS[k][1]) for k in kinds]) & ~coloured
    tensor = lambda x: torch.from_numpy(np.asarray(x))  # noqa: E731
    en = unit(tensor(p["en"]))

    def material(sentences: np.ndarray, sources) -> dict:
        v, types = (np.concatenate([shots[s][i] for s in sources]) for i in (0, 1))
        use = seen & sentences
        fits, known = relevance([k for k, u in zip(kinds, use, strict=True) if u], types)
        some = fits.any(1)
        return {"q": tensor(p["vi"][sentences]), "en": en, "en_of": tensor(p["en_of"][sentences]).long(),
                "pq": tensor(p["vi"][use][some]), "v": tensor(v), "fits": tensor(fits[some]), "known": tensor(known[some])}

    def move(x: np.ndarray, m) -> np.ndarray:
        return unit(tensor(x) @ m + tensor(x)).numpy()

    held = {s: material(dev, [s]) for s in shots}

    def ranks(m, source: str) -> float:
        h = held[source]
        score = move(h["pq"].numpy(), m) @ h["v"].numpy().T
        return float(np.mean([average_precision(a[k], f[k]) for a, f, k in zip(score, h["fits"].numpy(), h["known"].numpy(), strict=True)]))

    def right(m) -> float:
        return float(((move(p["vi"][dev], m) @ en.numpy().T).argmax(1) == p["en_of"][dev]).mean())

    zero, tried = torch.zeros(512, 512), []
    row = lambda ms: {**{f"mAP {s}": round(ranks(m, s), 4) for s, m in ms.items()}, "đúng nghĩa": round(float(np.mean([right(m) for m in ms.values()])), 4)}  # noqa: E731
    base = row(dict.fromkeys(shots, zero))
    print(f"{(~dev).sum()} câu train, {dev.sum()} câu dev; ảnh:", {s: len(t) for s, (_, t) in shots.items()}, flush=True)
    print("chưa train:", base, flush=True)
    parts = {s: material(~dev, [o for o in shots if o != s]) for s in shots}
    for meaning, picture, decay in itertools.product((0.0, 1.0), (0.0, 1.0), (0.003, 0.01, 0.1)):
        if meaning or picture:
            got = row({s: train(parts[s], meaning, picture, decay) for s in shots})
            tried.append({"nghĩa": meaning, "ảnh": picture, "kéo về 0": decay, **got, "mAP trung bình": round(float(np.mean([got[f"mAP {s}"] for s in shots])), 4)})
            print(tried[-1], flush=True)
    best = max(tried, key=lambda r: r["mAP trung bình"] + r["đúng nghĩa"])
    chosen = train(material(np.ones(len(kinds), bool), list(shots)), best["nghĩa"], best["ảnh"], best["kéo về 0"])  # all sentences and sources
    print("chọn:", best, flush=True)

    tests, of = p["test_text"].tolist(), {t: i for i, t in enumerate(p["test_text"].tolist())}
    vehicles, colours = annotator_a()
    ids = list(vehicles)
    va = np.array([vehicles[i][1][0] for i in ids])
    va /= np.linalg.norm(va, axis=1, keepdims=True)
    pairs = [(q, np.array([(vehicles[i][0], colours[i]) == pair for i in ids])) for pair, q in phrases.TEST_COLOUR.items()]
    style = {str(v): k for k, vs in json.loads((OFF / "truck_styles.json").read_text(encoding="utf-8")).items() if k != "labelled_by" for v in vs}
    trucks = [(style[k.split("/")[1]], v.mean(0)) for k, (_, v) in sorted(truck3cam().items()) if k[:2] in ("c1", "c3") and k.split("/")[1] in style]
    vt = np.array([v / np.linalg.norm(v) for _, v in trucks])
    checks = {"loại và màu (người gán A)": (va, [(q, r) for q, r in pairs if r.any()]),
              "kiểu thùng xe tải (nhãn Claude)": (vt, [(q, np.array([k == kind for k, _ in trucks])) for kind, q in phrases.TEST_STYLE])}
    report = {"chưa train": base, "đã thử": tried, "đã chọn": best, "kiểm tra": {}}
    rng = np.random.default_rng(0)
    for title, (v, queries) in checks.items():
        rows = {}
        for label, m in {"chưa train": zero, "đã train": chosen}.items():
            q = move(p["test"][[of[t] for t, _ in queries]], m)
            rows[label] = np.array([average_precision(v @ a, r) for a, (_, r) in zip(q, queries, strict=True)])
        d = (rows["đã train"] - rows["chưa train"])[rng.integers(0, len(queries), (4000, len(queries)))].mean(1)
        chance = float(np.mean([r.mean() for _, r in queries]))
        report["kiểm tra"][title] = {"số câu": len(queries), "số ảnh": len(v), "xếp bừa": round(chance, 3), **{k: round(float(r.mean()), 3) for k, r in rows.items()},
                                     "chênh lệch 95%": [round(float(x), 3) for x in np.percentile(d, (2.5, 97.5))],
                                     "từng câu": {q: [round(float(rows[k][i]), 3) for k in rows] for i, (q, _) in enumerate(queries)}}
        print("==", title, {k: v for k, v in report["kiểm tra"][title].items() if k != "từng câu"})
    before, after = (move(p["test"], m) @ va.T for m in (zero, chosen))
    report["độ giống"] = {k: [round(float(x), 3) for x in np.percentile(s, (5, 50, 95, 99))] for k, s in {"chưa train": before, "đã train": after}.items()}
    print("độ giống câu–ảnh, phân vị 5/50/95/99:", report["độ giống"], "| số câu kiểm tra:", len(tests))
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / "text.npz", matrix=chosen.numpy().astype(np.float16))
    (HERE / "text_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
