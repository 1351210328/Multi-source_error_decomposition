"""Single full Train pass. Each optimizer step includes both folds and all 13 budgets."""
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from src.model_competition.evaluation_panel import compositions
from src.model_competition.tasks import train_episodes
from src.models.ger_v0.data import BUDGETS, VIEWS

from .model import DeepSets, SetModel, observed_rows


def training_order(episodes, record, index):
    episode, other = episodes
    # Half the tasks use the primary view and native prefix. The other half
    # rotate over field masks and the four preregistered coverage treatments.
    if index % 2 == 0:
        return "full", "prefix", episode.support
    variant = (index // 2) % 8
    if variant < 4:
        return VIEWS[variant + 1], "prefix", episode.support
    orders = compositions(episode, other, record.directory, (index // 16) % 5)
    name = tuple(orders)[variant - 4]
    if len(orders[name]) < BUDGETS[-1]:
        return "full", "capacity_fallback_prefix", episode.support
    return "full", name, orders[name][:BUDGETS[-1]]


def fold_loss(network, base, episode, support, view, target, y_scale, device):
    grid = episode.grid
    raw = grid.feature_rows(view).reshape(*grid.nominal.shape[:2], -1)
    rows = np.vstack((support[:, :2], episode.query))
    x = base.feature_scale.transform(raw[tuple(rows.T)])
    obs = observed_rows(grid, support, view, y_scale)
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    encoded = network.encode(tensor(x))
    contexts = network.contexts(encoded[:len(support)], tensor(obs), BUDGETS)
    predictions = network.decode(encoded[len(support):], contexts)
    return (predictions - tensor(target)[None]).square().mean()


def fit(data, base, seed, config, path, scales):
    started = perf_counter()
    torch.manual_seed(seed)
    device = config["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    network = DeepSets(len(base.feature_scale.center), config["hidden"]).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    records = data.records("Train")
    if not records or any(record.role != "Train" for record in records):
        raise ValueError("Expected Train installations only")
    order = np.random.default_rng(config["schedule_seed"]).permutation(len(records))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=len(order),
                                                           eta_min=config["learning_rate"] * .05)
    ge_scale = np.r_[scales["G"], scales["E"]]
    y_scale = np.array(scales["Y"])
    counts = Counter()
    history = []
    running = 0.
    for step, record_index in enumerate(order):
        record = records[record_index]
        episodes = train_episodes(data, record)
        ge, _ = data.train_labels(record)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        # Rotate which fold receives the intervention to avoid a fold shortcut.
        for fold in (0, 1):
            episode = episodes[fold]
            index = 2 * step + ((fold + step // 8) % 2)
            view, kind, support = training_order((episode, episodes[1-fold]), record, index)
            target = ge[tuple(episode.query.T)] / ge_scale
            loss = fold_loss(network, base, episode, support, view, target, y_scale, device)
            (loss / 2).backward()
            losses.append(loss.detach())
            counts[f"{view}/{kind}"] += 1
        torch.nn.utils.clip_grad_norm_(network.parameters(), config["clip_norm"], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        running += torch.stack(losses).mean().item()
        if (step + 1) % 100 == 0 or step + 1 == len(records):
            history.append({"installations": step + 1, "normalized_mse": running / (step % 100 + 1)})
            running = 0.
    model = SetModel(base, network.cpu().eval(), ge_scale, y_scale)
    model.save(path)
    return model, {
        "train_installations": len(records), "training_seconds": perf_counter() - started,
        "epochs": 1, "seed": seed, "device": device, "torch": str(torch.__version__),
        "parameters": sum(p.numel() for p in network.parameters()),
        "peak_cuda_bytes": (torch.cuda.max_memory_allocated(device)
                            if torch.device(device).type == "cuda" else None),
        "tasks_by_view_and_composition_per_budget": dict(counts),
        "tasks_per_budget": {str(b): 2 * len(records) for b in BUDGETS},
        "history": history,
    }
