"""Train on cached specialist outputs. No evaluation or selection on test during fit."""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import expit

from .data import loader, read_cache
from .evidence import sha256, write_json
from .fusion import Architecture, Fusion, drop_modalities, objective
from .metrics import bootstrap, comparisons, fit_calibration, localization, summarize


def restore(path: Path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["schema"] != 1:
        raise ValueError("Unknown checkpoint")
    model = Fusion(Architecture(**state["architecture"]))
    model.load_state_dict(state.pop("weights"))
    return model.eval().to(device), state


@torch.inference_mode()
def predict(model, records, device, batch=16, exclude=None):
    model.eval()
    z, y = [], []
    widths = model.config.widths
    for x, mask, time, label, _, context, aux in loader(records, widths, batch):
        if exclude is not None:
            mask[:, :, list(widths).index(exclude)] = False
        result = model(
            x.to(device), mask.to(device), time.to(device), context.to(device)
        )
        z.extend(result["logit"].cpu().tolist())
        y.extend(label.tolist())
    return np.array(y, dtype=int), np.array(z)


def has_local_supervision(training):
    """Require both local classes. Never infer a fake interval from a clip label."""
    classes = {
        win.get("target", -1)
        for row in training
        for win in row["windows"]
        if win["experts"]
    }
    return {0, 1} <= classes


def train(
    cache: Path,
    out: Path,
    epochs=30,
    batch=16,
    lr=3e-4,
    seed=42,
    device="cpu",
    patience=6,
    hidden=64,
    modality_dropout=0.2,
    research_only=False,
    ablation="full",
    segment_weight=0.5,
    aux_weight=0.25,
    miss_cost=1.0,
):
    started = perf_counter()
    if not (
        epochs > 0
        and batch > 0
        and lr > 0
        and patience > 0
        and 0 <= modality_dropout <= 1
    ):
        raise ValueError("Invalid optimization settings")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = read_cache(cache)
    training, validation = (
        [r for r in data["records"] if r["split"] == s] for s in ("train", "val")
    )
    for split in (training, validation):
        if {r["label"] for r in split} != {0, 1}:
            raise ValueError(
                "Training and validation both require real and fake examples"
            )
    out.mkdir(parents=True, exist_ok=False)
    calibration = [r for r in data["records"] if r["split"] == "cal"]
    if calibration and {r["label"] for r in calibration} != {0, 1}:
        raise ValueError("Calibration requires both classes")
    cfg = Architecture(data["widths"], hidden=hidden, version=2, ablation=ablation)
    model = Fusion(cfg).to(device)
    model.fit_scaler(list(loader(training, cfg.widths, batch)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    positives = sum(r["label"] for r in training)
    cost = torch.tensor((len(training) - positives) / positives, device=device)
    history, best, best_weights = [], float("inf"), None
    use_local = has_local_supervision(training)
    train_loader = loader(training, cfg.widths, batch, shuffle=True)
    for epoch in range(1, epochs + 1):
        total = 0.0
        model.train()
        for x, mask, time, y, local, context, aux in train_loader:
            optimizer.zero_grad(set_to_none=True)
            mask = drop_modalities(mask.to(device), modality_dropout)
            prediction = model(x.to(device), mask, time.to(device), context.to(device))
            loss = objective(
                prediction,
                y.to(device),
                local.to(device) if use_local else None,
                cost,
                aux.to(device),
                segment_weight,
                aux_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            total += loss.item() * len(y)
        y, z = predict(model, validation, device, batch)
        val_loss = float(np.mean(np.logaddexp(0, z) - y * z))
        if not np.isfinite(val_loss):
            raise ValueError("Nonfinite validation loss")
        history.append(
            dict(epoch=epoch, train_loss=total / len(training), validation_nll=val_loss)
        )
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            best_weights = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_weights)
    y, z = predict(model, calibration or validation, device, batch)
    temperature, threshold = fit_calibration(y, z, miss_cost)
    patterns = sorted(
        {
            tuple(sorted(win["experts"]))
            for r in training
            for win in r["windows"]
            if win["experts"]
        }
    )
    calibrated = dict(
        split="cal" if calibration else "val",
        temperature=temperature,
        threshold=threshold,
        miss_cost=miss_cost,
        metrics=summarize(y, expit(z / temperature), threshold),
    )
    write_json(out / "calibration.json", calibrated)
    write_json(
        out / "scaler.json",
        {
            k: getattr(model, k).cpu().tolist()
            for k in ("center", "scale", "ctx_center", "ctx_scale")
        },
    )
    write_json(
        out / "schema.json",
        dict(widths=cfg.widths, architecture=asdict(cfg), pipeline=data["pipeline"]),
    )
    metadata = dict(
        supervised_heads=[
            key
            for key in ("audio", "visual", "av")
            if any(r.get("label_" + key) is not None for r in training)
        ],
        research_only=research_only or not calibration,
        calibration=calibrated,
        training_seconds=perf_counter() - started,
        loss_weights=[1, segment_weight, aux_weight],
        device=str(device),
        local_supervision=use_local,
        training_patterns=[list(pattern) for pattern in patterns],
        schema=1,
        architecture=asdict(cfg),
        pipeline=data["pipeline"],
        cache_sha256=sha256(cache),
        seed=seed,
        best_epoch=best_epoch,
        temperature=temperature,
        threshold=threshold,
        options=dict(
            lr=lr,
            epochs=epochs,
            batch=batch,
            patience=patience,
            modality_dropout=modality_dropout,
        ),
        counts={
            "train": len(training),
            "val": len(validation),
            "cal": len(calibration),
        },
    )
    torch.save(dict(metadata, weights=best_weights), out / "fusion.pt")
    write_json(out / "history.json", dict(metadata, history=history))
    return metadata


def evaluate(cache: Path, checkpoint: Path, out: Path, device="cpu", repeats=500):
    model, state = restore(checkpoint, device)
    if sha256(cache) != state["cache_sha256"]:
        raise ValueError(
            "Cache changed. Include held-out datasets in the original split manifest"
        )
    data = read_cache(cache)
    if data["widths"] != model.config.widths or data["pipeline"] != state["pipeline"]:
        raise ValueError("Feature schema mismatch")
    records = [r for r in data["records"] if r["split"] == "test"]
    if not records:
        raise ValueError("No held-out observations")
    y, z = predict(model, records, device)
    t = state["threshold"]
    p = expit(z / state["temperature"])
    report = dict(
        checkpoint_sha256=sha256(checkpoint),
        metrics=summarize(y, p, t, curves=True),
        bootstrap=bootstrap(
            y, p, [r["group"] for r in records], t, repeats, state["seed"]
        ),
        by_dataset={},
        ablations={},
        specialists={},
    )
    for dataset in sorted({r["dataset"] for r in records}):
        idx = [i for i, r in enumerate(records) if r["dataset"] == dataset]
        report["by_dataset"][dataset] = summarize(y[idx], p[idx], t)
    truth = {}
    proposals = {}
    for row in records:
        temporal = row.get("metadata", {}).get("temporal", {})
        if temporal.get("status") == "OK" and (
            "fake_intervals" in row or row["label"] == 0
        ):
            truth[row["id"]] = row.get("fake_intervals", [])
            proposals[row["id"]] = [
                (w["score"], w["start"], w["end"]) for w in temporal["proposals"]
            ]
    report["temporal"] = localization(truth, proposals)
    report.update(comparisons(data, records, y, p, t))
    for name in model.config.widths:
        ids, scores, eligible = [], [], []
        for i, r in enumerate(records):
            subset = [
                w["experts"][name][0] for w in r["windows"] if name in w["experts"]
            ]
            if subset:
                ids.append(i)
                scores.append(float(expit(np.mean(subset))))
                if any(set(w["experts"]) - {name} for w in r["windows"]):
                    eligible.append(i)
        report["specialists"][name] = summarize(y[ids], scores) if ids else None
        if eligible:
            labels, logits = predict(
                model, [records[i] for i in eligible], device, exclude=name
            )
            report["ablations"][name] = dict(
                full=summarize(labels, p[eligible], t),
                removed=summarize(labels, expit(logits / state["temperature"]), t),
            )
    out.mkdir(parents=True, exist_ok=False)
    write_json(
        out / "scores.json",
        [
            dict(id=r["id"], label=r["label"], score=float(s))
            for r, s in zip(records, p)
        ],
    )
    write_json(out / "evaluation.json", report)
    return report


def recalibrate(cache, checkpoint, out, device="cpu", miss_cost=1.0):
    model, state = restore(checkpoint, device)
    if state["cache_sha256"] != sha256(cache):
        raise ValueError("Calibration requires the original cache")
    records = [r for r in read_cache(cache)["records"] if r["split"] == "cal"]
    if not records:
        raise ValueError("No dedicated calibration partition")
    y, z = predict(model, records, device)
    temp, cut = fit_calibration(y, z, miss_cost)
    profile = dict(
        split="cal",
        temperature=temp,
        threshold=cut,
        miss_cost=miss_cost,
        metrics=summarize(y, expit(z / temp), cut),
    )
    state.update(calibration=profile, temperature=temp, threshold=cut)
    out.mkdir(parents=True, exist_ok=False)
    torch.save(dict(state, weights=model.cpu().state_dict()), out / "fusion.pt")
    write_json(out / "calibration.json", profile)
    return profile
