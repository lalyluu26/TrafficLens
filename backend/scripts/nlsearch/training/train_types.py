"""Train the layer that tells car, truck and bus apart, and compare it with the CLIP prompts used so far.

    python -X utf8 backend/scripts/nlsearch/training/train_types.py

Multinomial logistic regression on frozen CLIP vectors. Training pictures: MIO-TCD, UA-DETRAC and the training part of
Khoa's Vietnamese set. Settings are chosen by leaving one source out: train on two, measure on the third, whose
cameras the layer has never seen. (Choosing on kept-out pictures of the same sources picked a layer that knew those
cameras by heart and did worse than the prompts on every other one.) testsets.py is only measured at the end. The trained scores can be added to those of the prompts (``blend``): the prompts know views and
vehicles that the training pictures lack. Result: ../nlsearch_overlay/trained/types.npz and types_report.json here."""

from __future__ import annotations

import json
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parents[2])]
from embed import DATA  # noqa: E402
from testsets import LABELLED_BY, all_types  # noqa: E402

OUT = HERE.parent / "nlsearch_overlay" / "trained"
APP = ("car", "truck", "bus")  # the order of vehicle_type.TYPES
FINE = ("car", "van", "truck", "pickup", "bus")
TO_APP = {"car": "car", "van": "car", "truck": "truck", "pickup": "truck", "bus": "bus"}
DEV = {"miotcd": 15, "detrac": 50, "khoa": 30}  # per cent of the groups kept out by train_text.py
SOURCE_TYPES = {"car": "car", "bus": "bus", "truck": "truck", "van": "van", "others": "truck",  # "others": UA-DETRAC
                "articulated_truck": "truck", "single_unit_truck": "truck", "pickup_truck": "pickup", "work_van": "van"}


def fold(group: str) -> int:
    """0..99, the same on every computer; all pictures of a group land on the same side of a split."""
    return zlib.crc32(group.encode()) % 100


def load(name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with np.load(DATA / f"vectors_{name}.npz") as z:
        v, kind, group = z["v"], z["type"], z["group"]
    four = kind != "motorcycle"
    v, kind, group = v[four], kind[four], group[four]
    y = np.array([FINE.index(SOURCE_TYPES[k]) for k in kind])
    dev = np.array([fold(g) < DEV[name] for g in group])
    return {"train": (v[~dev], y[~dev]), "dev": (v[dev], y[dev])}


def weights(labels: list[np.ndarray]) -> np.ndarray:
    """Every type weighs the same; inside a type a source counts by its number of pictures, but as 100 at most."""
    counts = np.array([np.bincount(t, minlength=len(FINE)) for t in labels])
    share = np.minimum(counts, 100) / np.maximum(np.minimum(counts, 100).sum(0), 1)
    w = np.concatenate([(share[s] / np.maximum(counts[s], 1))[t] for s, t in enumerate(labels)])
    return w * len(w) / w.sum()


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def to_app(p: np.ndarray) -> np.ndarray:
    return np.stack([p[:, [i for i, f in enumerate(FINE) if TO_APP[f] == t]].sum(1) for t in APP], axis=1)


def prompt_scores(vectors: np.ndarray, prompts: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    p = softmax(vectors @ prompts.T * 100.0)
    return np.stack([p[:, g].sum(1) for g in groups], axis=1)


def balanced(p: np.ndarray, y: np.ndarray) -> float:
    """Mean of the share recognised per app type; vans and pickups are left out, they have no clear class, and so are
    types with fewer than 10 pictures."""
    clear = np.isin(y, [FINE.index(t) for t in APP])
    truth, found = np.array([APP.index(FINE[i]) for i in y[clear]]), p[clear].argmax(1)
    return float(np.mean([(found[truth == t] == t).mean() for t in np.unique(truth) if (truth == t).sum() >= 10]))


def measure(vehicles: dict, score) -> dict:
    table = defaultdict(Counter)
    for truth, pictures in vehicles.values():
        table[truth][APP[int(score(pictures).sum(0).argmax())]] += 1
    row = {"bảng": {k: dict(v) for k, v in sorted(table.items()) if k in (*APP, "van", "pickup")}}
    for t in APP:
        total, called = sum(table[t].values()), sum(table[k][t] for k in APP)
        row[t] = {"có": total, "tìm được": table[t][t], "được gọi": called}
    return row


def tune(prompts: np.ndarray, groups: list[list[int]], x: np.ndarray, y: np.ndarray, w: np.ndarray, pull: float) -> tuple[np.ndarray, np.ndarray]:
    """Starts from the prompts and moves them as little as the pictures ask for: loss + pull · distance². Returns the
    weight (temperature included) and bias of every prompt."""
    import torch

    v, w_, start = torch.from_numpy(x), torch.from_numpy(w).float(), torch.from_numpy(prompts * 100.0)
    truth = torch.from_numpy(np.array([APP.index(TO_APP[f]) for f in FINE]))[torch.from_numpy(y)]
    move, bias = torch.zeros_like(start, requires_grad=True), torch.zeros(len(start), requires_grad=True)
    member = torch.stack([torch.tensor([i in g for i in range(len(start))]) for g in groups])
    optimiser = torch.optim.LBFGS([move, bias], max_iter=150, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        logp = torch.log_softmax(v @ (start + move).T + bias, dim=1)
        kinds = torch.stack([torch.logsumexp(logp[:, m], dim=1) for m in member], dim=1)
        loss = -(w_ * kinds.gather(1, truth[:, None])[:, 0]).mean() + pull * (move.square().sum() + bias.square().sum())
        loss.backward()
        return loss

    optimiser.step(closure)
    return (start + move).detach().numpy(), bias.detach().numpy()


def grouped(v: np.ndarray, weight: np.ndarray, bias: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    p = softmax(v @ weight.T + bias)
    return np.stack([p[:, g].sum(1) for g in groups], axis=1)


def main() -> None:
    from sklearn.linear_model import LogisticRegression

    with np.load(DATA / "prompts.npz") as z:
        prompts, groups = z["types"], [list(map(int, g.split())) for g in z["type_groups"]]
    sets = {name: load(name) for name in DEV}
    whole = {n: tuple(np.concatenate([s["train"][i], s["dev"][i]]) for i in (0, 1)) for n, s in sets.items()}

    def fit(names, c: float):
        x, y = (np.concatenate([whole[n][i] for n in names]) for i in (0, 1))
        model = LogisticRegression(C=c, max_iter=3000).fit(x, y, sample_weight=weights([whole[n][1] for n in names]))
        weight, bias = np.zeros((len(FINE), x.shape[1])), np.full(len(FINE), -1e3)  # a type without pictures never wins
        weight[model.classes_], bias[model.classes_] = model.coef_, model.intercept_
        return weight, bias

    report = {"ảnh": {n: dict(Counter(FINE[i] for i in t)) for n, (_, t) in whole.items()}, "chọn": []}
    zero = {n: prompt_scores(v, prompts, groups) for n, (v, _) in whole.items()}
    for c in (0.01, 0.03, 0.1, 0.3, 1, 3, 10):
        own = {}
        for n, (v, _) in whole.items():
            weight, bias = fit([o for o in whole if o != n], c)
            own[n] = to_app(softmax(v @ weight.T + bias))
        for blend in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):  # 1.0: the prompts alone, as before the training
            got = {n: balanced((1 - blend) * own[n] + blend * zero[n], t) for n, (_, t) in whole.items()}
            report["chọn"].append({"C": c, "blend": blend, **{n: round(g, 4) for n, g in got.items()}, "trung bình": round(float(np.mean(list(got.values()))), 4)})
    def clear(names):  # vans and pickups have no clear class, so they do not move the prompts
        x, y = (np.concatenate([whole[n][i] for n in names]) for i in (0, 1))
        keep = np.isin(y, [FINE.index(t) for t in APP])
        return x[keep], y[keep], weights([whole[n][1][np.isin(whole[n][1], [FINE.index(t) for t in APP])] for n in names])

    report["chọn, chỉnh câu mẫu"] = []
    for pull in (3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2):
        got = {n: balanced(grouped(v, *tune(prompts, groups, *clear([o for o in whole if o != n]), pull), groups), t) for n, (v, t) in whole.items()}
        report["chọn, chỉnh câu mẫu"].append({"kéo về câu mẫu": pull, **{n: round(g, 4) for n, g in got.items()}, "trung bình": round(float(np.mean(list(got.values()))), 4)})
        print(report["chọn, chỉnh câu mẫu"][-1], flush=True)
    free, row = (max(report[k], key=lambda r: r["trung bình"]) for k in ("chọn", "chọn, chỉnh câu mẫu"))
    base = next(r for r in report["chọn"] if r["blend"] == 1.0)
    print("câu mẫu, chưa train:", base)
    print("lớp tự do tốt nhất:", free)
    print("chỉnh câu mẫu tốt nhất:", row)
    report |= {"câu mẫu chưa train": base, "đã chọn": row}
    weight, bias = tune(prompts, groups, *clear(list(whole)), row["kéo về câu mẫu"])
    OUT.mkdir(exist_ok=True)
    np.savez(OUT / "types.npz", weight=to_float(weight), bias=to_float(bias),
             app=np.array([next(t for t, g in zip(APP, groups, strict=True) if i in g) for i in range(len(weight))]))

    with np.load(OUT / "types.npz") as z:  # measured with what was saved
        weight, bias, app = z["weight"], z["bias"], z["app"].tolist()
    old = lambda v: prompt_scores(v, prompts, groups)  # noqa: E731
    own = [[i for i, a in enumerate(app) if a == t] for t in APP]
    new = lambda v: grouped(v, weight, bias, own)  # noqa: E731
    report["kiểm tra"] = {}
    for name, vehicles in all_types().items():
        rows = {"câu mẫu (cũ)": measure(vehicles, old), "đã train": measure(vehicles, new)}
        report["kiểm tra"][name] = {"nhãn do": LABELLED_BY[name], **rows}
        print(f"== {name} (nhãn: {LABELLED_BY[name]})")
        for label, r in rows.items():
            print(f"  {label:14s}" + " | ".join(f"{t} tìm {r[t]['tìm được']}/{r[t]['có']} đúng {r[t]['tìm được']}/{r[t]['được gọi']}" for t in APP), "| van", r["bảng"].get("van"))
    (HERE / "types_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def to_float(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


if __name__ == "__main__":
    main()
