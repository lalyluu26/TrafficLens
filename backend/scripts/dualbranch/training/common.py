"""What both trainers share: two GPUs, losses, the training loop that can be continued, and the Re-ID threshold."""

from __future__ import annotations

import math
import os
import sys
import time
from collections.abc import Callable, Iterable
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # dualbranch_overlay


# --------------------------------------------------------------------------------------------------------------- GPUs
class _Gather(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, rank: int, world: int) -> torch.Tensor:
        ctx.rank, ctx.rows = rank, len(x)
        rows = [torch.empty_like(x) for _ in range(world)]
        dist.all_gather(rows, x.contiguous())
        return torch.cat(rows)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        grad = grad.contiguous().clone()
        dist.all_reduce(grad)
        return grad[ctx.rank * ctx.rows : (ctx.rank + 1) * ctx.rows], None, None


class Run:
    """One process of ``torchrun --nproc_per_node=2 …``, or the only process of ``python …``."""

    def __init__(self) -> None:
        self.world, self.rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
        cuda = torch.cuda.is_available()
        self.device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))) if cuda else torch.device("cpu")
        if cuda:
            torch.cuda.set_device(self.device)
        if self.world > 1:
            dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=1))  # process 0 evaluates alone

    @property
    def main(self) -> bool:
        return self.rank == 0

    def log(self, text: str) -> None:
        if self.main:
            print(time.strftime("%H:%M:%S"), text, flush=True)

    def main_first(self, action: Callable[[], Any]) -> Any:
        """Downloads: process 0 fills the cache, the others read it."""
        if self.main:
            out = action()
        if self.world > 1:
            dist.barrier()
        return out if self.main else action()

    def agree(self, value: bool) -> bool:
        """The answer of process 0."""
        if self.world == 1:
            return value
        flag = torch.tensor([int(value)], device=self.device)
        dist.broadcast(flag, 0)
        return bool(flag.item())

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """The rows of all processes. Gradients flow back to the process that owns a row, so a loss over the gathered
        batch has, after the averaging of DDP, exactly the gradient of one large batch."""
        if self.world == 1:
            return x
        return _Gather.apply(x, self.rank, self.world)

    def close(self) -> None:
        if self.world > 1:
            dist.destroy_process_group()


# ------------------------------------------------------------------------------------------------------------- losses
def info_nce(image: torch.Tensor, text: torch.Tensor, ids: torch.Tensor, ignore: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE; several rows of one vehicle are all right answers, pairs in ``ignore`` count for nothing."""
    logits = (scale * image @ text.T).masked_fill(ignore, -torch.inf)
    target = (ids[:, None] == ids[None]).float()
    target = target / target.sum(dim=1, keepdim=True)

    def one_way(m: torch.Tensor) -> torch.Tensor:
        return -(target * F.log_softmax(m, dim=1).masked_fill(ignore, 0.0)).sum(dim=1).mean()

    return (one_way(logits) + one_way(logits.T)) / 2


def circle(x: torch.Tensor, ids: torch.Tensor, ignore: torch.Tensor, margin: float = 0.4, gamma: float = 80.0) -> torch.Tensor:
    """Circle loss (Sun et al., CVPR 2020) over all pairs of unit vectors."""
    upper = torch.ones(len(x), len(x), dtype=torch.bool, device=x.device).triu(1)
    same, sim = ids[:, None] == ids[None], x @ x.T
    pos, neg = sim[upper & same], sim[upper & ~same & ~ignore]
    if not len(pos) or not len(neg):
        return x.sum() * 0.0
    p = -gamma * (1 + margin - pos).detach().clamp(min=0) * (pos - (1 - margin))
    n = gamma * (neg + margin).detach().clamp(min=0) * (neg - margin)
    return F.softplus(torch.logsumexp(p, 0) + torch.logsumexp(n, 0))


def sup_con(x: torch.Tensor, ids: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al., NeurIPS 2020, L_out) over unit vectors."""
    itself = torch.eye(len(x), dtype=torch.bool, device=x.device)
    positive = (ids[:, None] == ids[None]) & ~itself
    log_p = F.log_softmax((x @ x.T / temperature).masked_fill(itself, -torch.inf), dim=1).masked_fill(itself, 0.0)
    n = positive.sum(dim=1)
    return -((log_p * positive).sum(dim=1)[n > 0] / n[n > 0]).mean() if (n > 0).any() else x.sum() * 0.0


class ArcFace(nn.Module):
    """Logits with an angular margin (Deng et al., CVPR 2019), for cross-entropy."""

    def __init__(self, dim: int, classes: int, scale: float = 30.0, margin: float = 0.3) -> None:
        super().__init__()
        self.weight = nn.Parameter(nn.init.xavier_uniform_(torch.empty(classes, dim)))
        self.scale, self.margin = scale, margin

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        cos = F.linear(x, F.normalize(self.weight, dim=1)).clamp(-1 + 1e-6, 1 - 1e-6)
        angle = torch.acos(cos.gather(1, ids[:, None]))
        # past π − margin the cosine would rise again: a straight line continues it
        moved = torch.where(angle < math.pi - self.margin, torch.cos(angle + self.margin), torch.cos(angle) - self.margin * math.sin(self.margin))
        return self.scale * cos.scatter(1, ids[:, None], moved)


# --------------------------------------------------------------------------------------------------------- calibration
def reid_tau(same: np.ndarray, different: np.ndarray, false_accept: float = 0.01) -> tuple[float, dict[str, float]]:
    """KSE's τ (not given in the paper): the cosine that at most ``false_accept`` of the pairs of different vehicles
    exceed, and the share of same-vehicle pairs above it."""
    tau = float(np.quantile(different, 1 - false_accept))
    return tau, {"false_accept": false_accept, "true_accept": float((same > tau).mean()) if len(same) else float("nan"),
                 "same_pairs": int(len(same)), "different_pairs": int(len(different))}


# ------------------------------------------------------------------------------------------------------ training loop
def fit(
    run: Run,
    out: Path,
    net: nn.Module,
    *,
    batches: Callable[[int], Iterable[Any]],  # epoch → batches of this process; the same number in every process
    steps: int,  # per epoch
    loss_of: Callable[[nn.Module, Any], torch.Tensor],
    evaluate: Callable[[], tuple[float, dict[str, Any], dict[str, float]]],  # (score, metrics, calibration), process 0
    export: Callable[[dict[str, Any], dict[str, float]], None],  # called when the score is the best so far, process 0
    settings: dict[str, Any],  # what must not change between the parts of one training
    epochs: int,
    lr: float,
    warmup: float,  # share of all steps
    weight_decay: float,
    eval_every: int = 1,
    max_hours: float = 0.0,
) -> None:
    """AdamW, warm-up and cosine decay, fp16 on GPUs. ``last.pt`` is written after every epoch and continued from when it
    exists, because a Kaggle session is limited in time."""
    started, total = time.monotonic(), epochs * steps
    cuda = run.device.type == "cuda"
    net = net.to(run.device)
    if run.world > 1:
        net = nn.SyncBatchNorm.convert_sync_batchnorm(net) if cuda else net
        model = nn.parallel.DistributedDataParallel(net, device_ids=[run.device.index] if cuda else None)
    else:
        model = net
    trained = [p for p in net.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(
        [{"params": [p for p in trained if p.ndim > 1], "weight_decay": weight_decay},
         {"params": [p for p in trained if p.ndim <= 1], "weight_decay": 0.0}], lr=lr)
    first = max(1, int(warmup * total))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: (s + 1) / first if s < first else 0.5 * (1 + math.cos(math.pi * (s - first) / max(1, total - first))))
    scaler = torch.amp.GradScaler(run.device.type, enabled=cuda)

    last, begin, best = out / "last.pt", 0, -math.inf
    if last.is_file():
        state = torch.load(last, map_location="cpu", weights_only=True)
        changed = {k: (state["settings"].get(k), v) for k, v in settings.items() if state["settings"].get(k) != v}
        if changed:
            raise SystemExit(f"{last} belongs to a training with other settings (saved, now): {changed}. Use another --out.")
        net.load_state_dict(state["net"])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        begin, best = state["epoch"], state["best"]
        run.log(f"continue after epoch {begin} of {epochs}, best score {best:.4f}")

    for epoch in range(begin, epochs):
        model.train()
        seen, sums = 0, 0.0
        for batch in batches(epoch):
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(run.device.type, dtype=torch.float16, enabled=cuda):
                loss = loss_of(model, batch)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            nn.utils.clip_grad_norm_(trained, 5.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            seen, sums = seen + 1, sums + float(loss.detach())
            if seen % 50 == 0:
                run.log(f"epoch {epoch + 1} step {seen}/{steps} loss {sums / seen:.4f} lr {schedule.get_last_lr()[0]:.2e}")
        if seen != steps:
            raise RuntimeError(f"expected {steps} batches per epoch, got {seen}")
        if run.main:
            line = f"epoch {epoch + 1}/{epochs} loss {sums / seen:.4f}"
            if (epoch + 1) % eval_every == 0 or epoch + 1 == epochs:
                net.eval()
                with torch.inference_mode():
                    score, metrics, calibration = evaluate()
                line += f" score {score:.4f} {metrics}"
                if score > best:
                    best = score
                    export({**metrics, "epoch": epoch + 1}, calibration)
            part = last.with_suffix(".part")  # an interrupted write must not destroy the previous state
            torch.save({"net": net.state_dict(), "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": epoch + 1, "best": best, "settings": settings}, part)
            part.replace(last)
            run.log(line)
        if run.agree(max_hours > 0 and time.monotonic() - started > max_hours * 3600):
            run.log(f"--max-hours reached after epoch {epoch + 1}: run the same command again to continue")
            break
