"""Controlled SCUT-FBP5500 recovery on the official five-point rating scale."""
import argparse
import copy
import hashlib
import random
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from torch import nn
from torch.nn import functional as F
from torchvision.transforms import functional as TF
from model import MeanConstrainedScoreField, SharedScoreFieldHead, SparseLandauScoreField, score_mean_projection
from others import CoralLayer, create_baseline, DistributionLoss, DualLDLHead, CDLHead, HARNHead, DualLDLNetwork, CDLLDNetwork, HARNNetwork, PAPERS
ROOT = Path(__file__).resolve().parent
SCUT_ROOT = ROOT / "data" / "SCUT-FBP5500" / "SCUT-FBP5500_v2"
IMAGE_ROOT = SCUT_ROOT / "Images"
FEATURE_CACHE = SCUT_ROOT.parent / "scut_tipsv2_official448_frozen.pt"
TABLE_ROOT = ROOT / "outputs" / "tables"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ENCODER = "vit_base_patch14_reg1_tipsv2.webli"
METHODS = ("SLSF", "NIMA", "LDL", "CORAL", "OLDL", "Dual-LDL", "CDL", "H-ARN")
COUNTS = (1, 2, 3, 5, 10, 60)
METRICS = ("emd", "mae", "nll", "spearman", "pearson", "threshold_ece")
def read_scut_ratings(path, *, keep_rater_ids=False):
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    votes = {}
    with zipfile.ZipFile(path) as book:
        strings = ET.fromstring(book.read("xl/sharedStrings.xml"))
        shared = ["".join(t.text or "" for t in item.iter(ns + "t")) for item in strings.findall(ns + "si")]
        with book.open("xl/worksheets/sheet1.xml") as stream:
            for _, row in ET.iterparse(stream, events=("end",)):
                if row.tag != ns + "row":
                    continue
                values = {}
                for cell in row.findall(ns + "c"):
                    value = cell.findtext(ns + "v")
                    if value is not None:
                        values[cell.attrib["r"].rstrip("0123456789")] = shared[int(value)] if cell.get("t") == "s" else value
                filename = values.get("B", "")
                if filename.lower().endswith(".jpg"):
                    rater = int(values["A"])
                    rating = float(values["C"])
                    if not rating.is_integer() or not 1 <= rating <= 5 or rater in votes.setdefault(filename, {}):
                        raise ValueError(f"Invalid or duplicate vote {filename} {rater} {rating}")
                    votes[filename][rater] = int(rating)
                row.clear()
    if len(votes) != 5500 or any(len(records) != 60 for records in votes.values()):
        raise ValueError("Expected 5500 photographs with 60 distinct raters apiece")
    if keep_rater_ids:
        return votes
    return {name: np.asarray([rating for _, rating in sorted(records.items())]) for name, records in votes.items()}
def split_photo_names(fold, pool):
    path = SCUT_ROOT / "train_test_files" / "5_folders_cross_validations_files" / f"cross_validation_{fold}"
    official = {}
    for partition in ("train", "test"):
        official[partition] = [line.split()[0] for line in (path / f"{partition}_{fold}.txt").read_text().splitlines() if line.strip()]
    if len(set(official["train"])) != 4400 or len(set(official["test"])) != 1100 or set(official["train"]) & set(official["test"]):
        raise ValueError("Official train/test splits failed uniqueness checks")
    if set(official["train"] + official["test"]) != set(pool):
        raise ValueError("Released image and rating IDs disagree")
    ordered = sorted(official["train"], key=lambda name: hashlib.sha256(("scut-internal-validation-42/" + name).encode()).digest())
    return ordered[440:], ordered[:440], official["test"]
def histogram(ratings):
    return np.bincount(ratings - 1, minlength=5) / len(ratings)
def sparse_labels(names, votes, seed, count, *, start=0):
    targets = []
    for name in names:
        entropy = int.from_bytes(hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8], "little")
        sequence = np.random.default_rng(entropy).permutation(votes[name])
        targets.append(histogram(sequence[start:start + count]))
    return torch.tensor(np.stack(targets), dtype=torch.float32, device=DEVICE)
def load_images(names):
    images = []
    for name in names:
        with Image.open(IMAGE_ROOT / name) as image:
            images.append(TF.to_tensor(image.convert("RGB")))
    return torch.stack(images)
def load_features(names):
    if not FEATURE_CACHE.exists():
        encoder = create_baseline("TIPSV2", pretrained=True).to(DEVICE).eval()
        values = []
        with torch.inference_mode(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            for start in range(0, len(names), 12):
                values.append(encoder.extract_features(load_images(names[start:start + 12]).to(DEVICE)).float().cpu())
        features = torch.cat(values)
        torch.save(dict(names=names, model=ENCODER, size=448, features=features), FEATURE_CACHE)
    cache = torch.load(FEATURE_CACHE, map_location="cpu", weights_only=True)
    if cache["names"] != names or cache["model"] != ENCODER or cache["size"] != 448:
        raise ValueError("Frozen feature cache does not match this dataset and encoder")
    values = cache["features"]
    if values.shape != (len(names), 768) or not torch.isfinite(values).all():
        raise ValueError("Invalid TIPSv2 cache")
    return values.to(DEVICE)
class CachedEncoder(nn.Module):
    global_only = True
    embed_dim = 768
def build_model(method, train_y):
    if method == "SLSF":
        model = SparseLandauScoreField(pretrained=False, backbone=CachedEncoder(), width=24, dropout=0.10, evidence_base=0.1).to(DEVICE)
        prior = train_y.mean(dim=0).repeat_interleave(2) * 0.5
        model.set_prior(prior)
        return model
    if method == "Dual-LDL":
        return DualLDLHead(768, min_score=1.0, max_score=5.0, interval=0.1).to(DEVICE)
    if method == "CDL":
        return CDLHead(768, n_bins=5).to(DEVICE)
    if method == "H-ARN":
        return HARNHead(768, n_bins=5, token_count=49, token_dim=64, num_heads=8).to(DEVICE)
    head = CoralLayer(768, num_classes=5) if method == "CORAL" else nn.Linear(768, 5)
    if method != "CORAL":
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)
    return nn.Sequential(nn.Dropout(0.10), head).to(DEVICE)
def components(method, model, x):
    if method == "SLSF":
        logp, alpha = model.forward_from_features(x)
        return logp.exp().reshape(-1, 5, 2).sum(-1), alpha.reshape(-1, 5, 2).sum(-1), logp
    if method == "Dual-LDL":
        interval = model(x)
        return model.aggregate_ratings(interval), None, interval
    if method == "CDL":
        p, alpha, _ = model(x, return_concentration=True)
        return p, alpha, p.log()
    if method == "H-ARN":
        mean, logvar = model(x)
        return model.distribution(mean, logvar, min_score=1.0, max_score=5.0), None, (mean, logvar)
    logits = model(x)
    if method == "CORAL":
        exceedance = torch.sigmoid(logits).cummin(1).values
        p = torch.cat((1 - exceedance[:, :1], exceedance[:, :-1] - exceedance[:, 1:], exceedance[:, -1:]), dim=1)
    else:
        p = logits.softmax(1)
    return p, None, logits
def sse_loss(p, alpha, logp, y, prior, count):
    axis = torch.arange(1, 6, device=p.device, dtype=p.dtype)
    pred_mean = p @ axis
    true_mean = y @ axis
    p_safe = p.clamp_min(1e-8)
    smooth = (count * y + 0.35 * prior) / (count + 0.35)
    ce = -(smooth * p_safe.log()).sum(1)
    a = alpha.clamp_min(1e-6)
    total = a.sum(1)
    dm = (torch.lgamma(total + count) - torch.lgamma(total) - (torch.lgamma(a + count * y) - torch.lgamma(a)).sum(1)) / count
    emd = (p.cumsum(1) - y.cumsum(1)).square().mean(1).clamp_min(1e-8).sqrt()
    normalized_mae = F.smooth_l1_loss((pred_mean - true_mean) * 2.25, torch.zeros_like(true_mean), reduction="none") / 9
    scaled_mean = 1 + (true_mean - 1) * 2.25
    reliability = (count / (count + 0.35)) ** 0.5
    tail = (y[:, 3:].sum(1) - p[:, 3:].sum(1) - 0.02).relu().square()
    tail = tail * torch.sigmoid((scaled_mean - 6.75) / 0.65) * (count / (count + 1)) ** 0.5 * reliability
    entropy = ((p * p_safe.log()).sum(1) - (smooth * smooth.clamp_min(1e-8).log()).sum(1)).square() * reliability / np.log(5.0) ** 2
    curvature = logp.diff(n=2, dim=1).square().mean(1)
    loss = (0.02 * dm + 0.50 * ce + emd + normalized_mae + 0.05 * tail + 0.02 * entropy + 0.002 * curvature).mean()
    deltas = (true_mean[:, None] - true_mean) * 2.25
    pairs = torch.triu(deltas.abs() >= 0.35, diagonal=1)
    ordered_deltas = torch.sign(deltas) * (pred_mean[:, None] - pred_mean) * 2.25
    rank_loss = (F.softplus(-ordered_deltas / 0.30) * pairs).sum() / pairs.sum().clamp_min(1)
    loss = loss + 0.2 * rank_loss
    if count >= 2:
        observed_variance = (y * ((axis - true_mean[:, None]) * 2.25).square()).sum(1)
        signal = ((scaled_mean - scaled_mean.mean()).square() - observed_variance / count).clamp_min(0).mean()
        spread = ((pred_mean.var(unbiased=False) * 2.25 ** 2 - signal) / 2).square()
        loss = loss + 0.05 * spread
    return loss
def objective(method, model, x, y, prior, count):
    if method == "Dual-LDL":
        interval = model(x)
        axis = torch.arange(1, 6, device=x.device, dtype=x.dtype)
        mean = y @ axis
        variance = (y * (axis.view(1, -1) - mean.view(-1, 1)).square()).sum(1)
        target_interval = DualLDLHead.laplace_target(mean, variance.sqrt(), 1.0, 5.0, 0.1)
        rating = model.aggregate_ratings(interval)
        pred_mean = model.predicted_score(interval)
        loss_ad = torch.linalg.vector_norm(interval - target_interval, dim=1).mean()
        loss_rd = torch.linalg.vector_norm(rating - y, dim=1).mean()
        loss_score = (torch.exp((pred_mean - mean).abs().clamp_max(4.0)) - 1.0).mean()
        return loss_ad + loss_rd + loss_score
    if method == "CDL":
        probs, alpha, _ = model(x, return_concentration=True)
        return CDLHead.amse(probs, alpha, y)
    if method == "H-ARN":
        mean, logvar = model(x)
        axis = torch.arange(1, 6, device=x.device, dtype=x.dtype)
        target_mean = y @ axis
        return HARNHead.gaussian_nll(mean, logvar, target_mean)
    p, alpha, logits = components(method, model, x)
    if method == "SLSF":
        return sse_loss(p, alpha, logits, y, prior, count)
    if method == "CORAL":
        return F.binary_cross_entropy_with_logits(logits, 1 - y.cumsum(1)[:, :-1])
    if method == "NIMA":
        return (p.cumsum(1) - y.cumsum(1)).square().mean()
    if method == "LDL":
        return torch.linalg.vector_norm(p - y, dim=1).mean()
    axis = torch.arange(5, device=x.device, dtype=x.dtype)
    affinity = 1 - (axis[:, None] - axis).abs() / 5
    diff = (p - y).abs()
    return 0.1 * (diff @ affinity * diff).sum(1).mean()
def fit(method, train_x, train_y, val_x, val_y, count, seed, epochs, patience):
    torch.manual_seed(seed)
    model = build_model(method, train_y)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.00035, weight_decay=0.035)
    prior = train_y.mean(0)
    best_val = float("inf")
    selected = None
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(train_y), device=DEVICE).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss = objective(method, model, train_x[idx], train_y[idx], prior, count)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            prob = components(method, model, val_x)[0]
            val_emd = float((prob.cumsum(1) - val_y.cumsum(1)).square().mean(1).sqrt().mean())
        if val_emd < best_val:
            best_val = val_emd
            best_epoch = epoch
            selected = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(selected)
    return model.eval(), best_epoch
def sparse_distribution_objective(logp, alpha, targets, counts, prior, levels,
                                  squared_cdf_weight, rank_weight, order_probability_mix):
    """Score the rating CDF, with a separate equal-weight mean ranking term."""
    probabilities = logp.exp()
    cdf_error = probabilities.cumsum(dim=1) - targets.cumsum(dim=1)
    squared_cdf = cdf_error.square().mean(dim=1)
    cdf_loss = 4.0 * squared_cdf
    if squared_cdf_weight < 1.0:
        cdf_loss = (squared_cdf_weight * cdf_loss
                    + (1.0 - squared_cdf_weight) * squared_cdf.clamp_min(1e-8).sqrt())

    predicted_mean = probabilities @ levels
    target_mean = targets @ levels
    calibration_target = (counts[:, None] * targets + 0.35 * prior) / (counts[:, None] + 0.35)
    cross_entropy = -(calibration_target * logp).sum(dim=1)
    mean_loss = 2.0 * ((predicted_mean - target_mean) / 9.0).square()
    vote_histogram = targets * counts[:, None]
    alpha = alpha.clamp_min(1e-6)
    concentration = alpha.sum(dim=1)
    dm = (torch.lgamma(concentration + counts) - torch.lgamma(concentration)
          - (torch.lgamma(alpha + vote_histogram) - torch.lgamma(alpha)).sum(dim=1)) / counts
    weight = counts.pow(0.25).clamp(max=1.5)
    point = 0.5 * cross_entropy + cdf_loss + mean_loss + 0.02 * dm
    target_delta = target_mean[:, None] - target_mean
    pairs = torch.triu(target_delta.abs() >= 0.35, diagonal=1)
    ordered = target_delta.sign() * (predicted_mean[:, None] - predicted_mean)
    pair_loss = F.softplus(-ordered / 0.30)
    if order_probability_mix:
        predicted_order = probabilities @ (probabilities.cumsum(dim=1) - 0.5 * probabilities).T
        observed_order = targets @ (targets.cumsum(dim=1) - 0.5 * targets).T
        distribution_loss = F.binary_cross_entropy(
            predicted_order.clamp(1e-6, 1 - 1e-6), observed_order.clamp(0, 1), reduction="none",
        )
        pair_loss = torch.lerp(pair_loss, distribution_loss, order_probability_mix)
    ranking = (pair_loss * pairs).sum() / pairs.sum().clamp_min(1)
    return (weight * point).sum() / weight.sum() + rank_weight * ranking


def anchored_score_objective(logp, location, targets, counts, prior, levels, rank_weight,
                             location_weight, teacher=None, teacher_weight=0.0,
                             prior_pseudocount=0.15, image_weight_power=0.20):
    """Fit an ordinal distribution and its location with separate supervision."""
    observation_mean = targets @ levels
    reference = (counts[:, None] * targets + prior_pseudocount * prior) / (counts[:, None] + prior_pseudocount)
    location_target = observation_mean
    if teacher is not None:
        reference = torch.lerp(reference, teacher, teacher_weight)
        location_target = torch.lerp(observation_mean, teacher @ levels, teacher_weight)
    cdf_error = logp.exp().cumsum(dim=1) - reference.cumsum(dim=1)
    distribution = -(reference * logp).sum(dim=1) + 2.0 * cdf_error.square().mean(dim=1)
    mean_error = F.smooth_l1_loss(location, location_target, beta=0.12, reduction="none")
    reliability = counts.pow(image_weight_power).clamp(max=1.5)
    difference = observation_mean[:, None] - observation_mean
    eligible = torch.triu(difference.abs() >= 0.35 / 9, diagonal=1)
    ordered = difference.sign() * (location[:, None] - location)
    ranking = (F.softplus(-ordered * 30) * eligible).sum() / eligible.sum().clamp_min(1)
    point = distribution + location_weight * mean_error
    return (reliability * point).sum() / reliability.sum() + rank_weight * ranking


def mix_ordinal_batch(features, targets, counts, teacher, levels, strength, generator):
    """Interpolate descriptors and supervision between nearby observed scores."""
    if len(targets) < 2:
        return features, targets, counts, teacher
    order = (targets @ levels).argsort(stable=True)
    positions = order.argsort()
    offsets = torch.randint(-8, 9, (len(targets),), device=targets.device, generator=generator)
    partner = order[(positions + offsets).clamp(0, len(targets) - 1)]
    draws = torch.rand((len(targets), 2), device=targets.device, generator=generator)
    weight = strength * draws[:, 0] * (draws[:, 1] < 0.75)
    mixed_teacher = None if teacher is None else torch.lerp(teacher, teacher[partner], weight[:, None])
    return (
        torch.lerp(features, features[partner], weight[:, None]),
        torch.lerp(targets, targets[partner], weight[:, None]),
        torch.lerp(counts, counts[partner], weight),
        mixed_teacher,
    )


def fit_shared_score_head(train_x, train_y, train_counts, val_x, val_y,
                          *, seed, correction, direct_scale=1.0, lr=0.001,
                          weight_decay=0.05, dropout=0.10, objective_name="proper",
                          output_temperature=1.10, modes=4, prior_logit_weight=0.0,
                          rank_weight=0.20, linear_force=False, order_probability_mix=0.0,
                          epochs=60, patience=10, incumbent_recipe=False, teacher=None,
                          teacher_weight=0.0, location_weight=4.0, ema_step=None,
                          location_gradient=False, enforce_mean=True,
                          prior_pseudocount=0.15, image_weight_power=0.20,
                          ordinal_mix=0.0, prior_strength=1.0, batch_size=None):
    """Fit a shared prediction head using only train and validation data."""
    if not 0.0 <= ordinal_mix <= 1.0:
        raise ValueError("Ordinal mixing strength must be between zero and one")
    torch.manual_seed(seed)
    feature_dim, bins = train_x.shape[1], train_y.shape[1]
    if batch_size is None:
        batch_size = 128 if bins == 10 else 256
    device = train_x.device
    mix_generator = torch.Generator(device=device).manual_seed(seed) if ordinal_mix else None
    prior = (train_y * train_counts[:, None]).sum(dim=0) / train_counts.sum()
    levels = torch.linspace(1.0, 10.0, bins, device=device)
    anchored = objective_name == "anchored"
    standard = objective_name == "standard"
    if anchored:
        model = MeanConstrainedScoreField(
            feature_dim, bins, correction, dropout, direct_scale, enforce_mean=enforce_mean,
            prior_strength=prior_strength,
        ).to(device)
    else:
        model = SharedScoreFieldHead(
            feature_dim, bins, correction, dropout, direct_scale, output_temperature,
            modes=modes, prior_logit_weight=prior_logit_weight, linear_force=linear_force,
            input_dropout=0.05 if incumbent_recipe else 0.0,
            input_noise=0.025 if incumbent_recipe else 0.02,
        ).to(device)
    model.set_training_statistics(train_x, prior)
    if standard:
        # The FaceScore MLP adds 1e-3 to each cell of the empirical prior.
        model.prior_probs.copy_((prior + 1e-3) / (prior.sum() + bins * 1e-3))
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=lr,
    )
    rating_loss = None
    if standard or (objective_name == "legacy" and bins == 10):
        rating_loss = DistributionLoss(
            prior=prior, alpha=0.1, dm_weight=0.02, ce_weight=0.50, emd_weight=1.0,
            mean_weight=1.0, rank_weight=rank_weight, rank_temperature=0.30, rdrop_weight=0.02,
            tail_weight=0.05, tail_margin=0.02, target_smoothing=0.35, entropy_weight=0.02,
            count_weight_power=0.25, count_weight_max=1.5, spread_weight=0.05,
            field_smooth_weight=0.002,
        ).to(device)

    def score(result):
        if bins != 10:
            return result["emd"]
        return (0.25 * result["emd"] / 0.23 + 0.025 * result["mae"] / 1.13
                + 0.45 * result["nll"] / 1.84 + 0.275 * (1.0 - result["spearman"]) / 0.45)

    count = int(train_counts[0])
    parameters = tuple(model.parameters())
    averages = [parameter.detach().clone() for parameter in parameters]
    if ema_step is None:
        ema_step = 0.005 if incumbent_recipe else 0.02
    unit_levels = (levels - 1.0) / 9.0
    best_score, best_epoch, selected, best_metrics = float("inf"), 0, None, None
    best_nll, nll_wait = float("inf"), 0
    learning_rate_floor = 1 / 6 if incumbent_recipe else 0.15
    improvement = 1e-5 if incumbent_recipe else 1e-6
    schedule_epochs = 60 if standard else epochs
    for epoch in range(1, epochs + 1):
        warmup = min(1.0, 0.3 + 0.7 * epoch / 4.0) if incumbent_recipe else min(1.0, (epoch + 1) / 4.0)
        progress = min(1.0, max(0.0, (epoch - 4) / max(1, schedule_epochs - 4)))
        learning_rate = lr * warmup * (learning_rate_floor
                                      + (1 - learning_rate_floor) * (1 + np.cos(np.pi * progress)) / 2)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        model.train()
        for batch in torch.randperm(len(train_y), device=device).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            features, targets, counts = train_x[batch], train_y[batch], train_counts[batch]
            batch_teacher = teacher[batch] if teacher is not None else None
            if ordinal_mix:
                features, targets, counts, batch_teacher = mix_ordinal_batch(
                    features, targets, counts, batch_teacher, unit_levels, ordinal_mix, mix_generator,
                )
            if anchored:
                logp, location = model(features, detach_location=not location_gradient)
                loss = anchored_score_objective(
                    logp, location, targets, counts, prior, unit_levels, rank_weight,
                    location_weight, batch_teacher, teacher_weight,
                    prior_pseudocount, image_weight_power,
                )
            elif rating_loss is not None:
                if incumbent_recipe:
                    logps, concentrations = model(features, return_pair=True)
                else:
                    logp, alpha = model(features)
                    other_logp, other_alpha = model(features)
                    logps = logp, other_logp
                    concentrations = alpha, other_alpha
                loss = rating_loss(logps, targets, counts, concentrations)
            else:
                logp, alpha = model(features)
                if objective_name == "legacy":
                    loss = sse_loss(logp.exp(), alpha, logp, targets, prior, count)
                else:
                    mix = 0.5 if objective_name == "mixed" else 1.0
                    loss = sparse_distribution_objective(
                        logp, alpha, targets, counts, prior, levels, mix, rank_weight, order_probability_mix,
                    )
            if not anchored and batch_teacher is not None:
                distilled = logps[0] if rating_loss is not None else logp
                loss = (1.0 - teacher_weight) * loss - teacher_weight * (batch_teacher * distilled).sum(dim=1).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                torch._foreach_lerp_(averages, [p.detach() for p in parameters], ema_step)

        model.eval()
        with torch.inference_mode():
            current = [p.detach().clone() for p in parameters]
            for param, average in zip(parameters, averages):
                param.copy_(average)
            result, _ = metrics(model(val_x)[0].exp(), val_y)
            value = score(result)
            if value < best_score - improvement:
                best_score, best_epoch, best_metrics = value, epoch, result
                selected = copy.deepcopy(model.state_dict())
            for param, previous in zip(parameters, current):
                param.copy_(previous)
        if incumbent_recipe and not standard:
            if result["nll"] < best_nll - 1e-5:
                best_nll, nll_wait = result["nll"], 0
            else:
                nll_wait += 1
        if epoch - best_epoch >= patience or (incumbent_recipe and nll_wait >= 6):
            break
    if selected is None:
        raise RuntimeError("No finite validation checkpoint for the shared score head")
    model.load_state_dict(selected)
    return model.eval(), best_epoch, best_score, best_metrics


def calibrate_score_probabilities(log_probs, temperature=1.0, tilt=0.0):
    """Adjust sharpness and score offset using validation-fitted scalars."""
    levels = torch.linspace(-1.0, 1.0, log_probs.shape[1], device=log_probs.device)
    return (log_probs / temperature + tilt * levels).softmax(dim=1)


@torch.no_grad()
def kernel_score_distributions(features, histograms, counts, query=None, *, gamma=1.5,
                               regularization=1.4, seed=4107):
    """Build cross-fitted soft targets and optionally predict new descriptors."""
    centered = features.float() - features.float().mean(dim=0)
    bank = F.normalize(centered, dim=1)
    cosine = (bank @ bank.T).clamp(-1, 1)
    kernel = cosine if gamma == 0 else ((cosine - 1) * gamma).exp()
    query_kernel = None
    if query is not None:
        query_bank = F.normalize(query.float() - features.float().mean(dim=0), dim=1)
        similarity = (query_bank @ bank.T).clamp(-1, 1)
        query_kernel = similarity if gamma == 0 else ((similarity - 1) * gamma).exp()
    weight = counts.float().pow(0.20).clamp(1.0, 1.8)
    levels = torch.linspace(0, 1, histograms.shape[1], device=features.device)

    def predict(training, similarity):
        local_weights = weight[training]
        y = histograms[training].float()
        prior = (y * local_weights[:, None]).sum(dim=0) / local_weights.sum()
        gram = kernel[training][:, training]
        gram.diagonal().add_(regularization / local_weights)
        coeff = torch.cholesky_solve(y - prior, torch.linalg.cholesky(gram))
        estimate = similarity[:, training] @ coeff + prior
        location = estimate @ levels
        nonnegative = estimate.clamp_min(0)
        support = nonnegative / nonnegative.sum(dim=1, keepdim=True).clamp_min(1e-8)
        base = (0.96 * support + 0.04 * prior).clamp_min(1e-7)
        return score_mean_projection(base.log(), location).exp()

    permutation = torch.randperm(len(bank), generator=torch.Generator().manual_seed(seed)).to(bank.device)
    partitions = permutation.tensor_split(5)
    softened = torch.empty_like(histograms)
    for index, excluded in enumerate(partitions):
        included = torch.cat(partitions[:index] + partitions[index + 1:])
        softened[excluded] = predict(included, kernel[excluded])
    if query_kernel is None:
        return softened
    all_rows = torch.arange(len(bank), device=bank.device)
    return softened, predict(all_rows, query_kernel)


def metrics(pred, target):
    pred = pred.detach().cpu().double().numpy()
    target = target.detach().cpu().double().numpy()
    if not np.isfinite(pred).all() or pred.min() < -1e-6 or not np.allclose(pred.sum(1), 1.0, atol=1e-5):
        raise ValueError("Invalid predicted distribution")
    pc = pred.cumsum(1)
    tc = target.cumsum(1)
    emd = np.sqrt(np.square(pc - tc).mean(1))
    levels = np.arange(1, pred.shape[1] + 1)
    pm = pred @ levels
    tm = target @ levels
    ece = 0.0
    thresholds = pred.shape[1] - 1
    for k in range(thresholds):
        bins = np.clip((pc[:, k] * 10).astype(int), 0, 9)
        for b in np.unique(bins):
            mask = bins == b
            ece += abs((pc[mask, k] - tc[mask, k]).sum()) / (thresholds * len(bins))
    return dict(emd=emd.mean(), mae=np.abs(pm - tm).mean(), nll=-(target * np.log(pred.clip(1e-8, 1))).sum(1).mean(), spearman=spearmanr(pm, tm).statistic, pearson=pearsonr(pm, tm).statistic, threshold_ece=ece), emd
def paired_intervals(per_photo, controls=METHODS[1:]):
    rows = []
    rng = np.random.default_rng(4107)
    for count in COUNTS:
        full = np.stack(per_photo[count, "SLSF"]).mean(0)
        resamples = rng.integers(0, len(full), (2000, len(full)))
        for method in controls:
            delta = full - np.stack(per_photo[count, method]).mean(0)
            lower, upper = np.quantile(delta[resamples].mean(1), (0.025, 0.975))
            rows.append(dict(count=count, control=method, delta_emd=delta.mean(), ci_lower=lower, ci_upper=upper))
    return pd.DataFrame(rows, columns=['count', 'control', 'delta_emd', 'ci_lower', 'ci_upper'])
def original_dataset(dataset, fold):
    """Use the same image partitions as the shared-encoder experiments."""
    if dataset == "SCUT-FBP5500":
        votes = read_scut_ratings(SCUT_ROOT / "All_Ratings.xlsx")
        partitions = split_photo_names(fold, sorted(votes))
        paths = [[IMAGE_ROOT / name for name in part] for part in partitions]
        return paths, [sparse_labels(part, votes, 0, 60) for part in partitions]
    if dataset == "MEBeauty":
        from mebeauty_experiment import build_records, load_generic_ratings

        ratings = load_generic_ratings()
        records = [build_records(split, ratings) for split in ("train", "val", "test")]
        paths = [[r["image_path"] for r in part] for part in records]
        labels = [torch.from_numpy(np.stack([r["target"] for r in part])).to(DEVICE) for part in records]
        return paths, labels
    from rating_dataset import RatingDataset

    fit = RatingDataset(ROOT / "data" / "face_data")
    test = RatingDataset(ROOT / "data" / "test_face_data")
    validation_file = ROOT / "data" / "validation_files.txt"
    val_names = {Path(line.strip()).name for line in validation_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()}
    paths = [
        [p for p in fit.image_paths if p.name not in val_names],
        [p for p in fit.image_paths if p.name in val_names],
        test.image_paths,
    ]
    labels = []
    for split in paths:
        counts = np.stack([np.bincount(np.asarray(fit._read_scores(p.with_suffix(".txt"))) - 1, minlength=10) for p in split])
        labels.append(torch.tensor(counts / counts.sum(1, keepdims=True), device=DEVICE, dtype=torch.float32))
    return paths, labels


def load_original_images(paths, is_dual, size=224, device=DEVICE):
    def read_image(path):
        with Image.open(path) as image:
            image = image.convert("RGB")
            if is_dual:
                image = TF.center_crop(TF.resize(image, 256, interpolation=TF.InterpolationMode.BILINEAR), [224, 224])
            else:
                image = image.resize((size, size), Image.Resampling.BILINEAR)
            return np.asarray(image, dtype=np.uint8)

    with ThreadPoolExecutor(max_workers=6) as pool:
        images = np.stack(list(pool.map(read_image, paths)))
    return torch.from_numpy(images).to(device)


def cdl_features(dataset, paths):
    if dataset == "SCUT-FBP5500":
        names = sorted(p.name for part in paths for p in part)
        cache = load_features(names)
        index = {name: i for i, name in enumerate(names)}
        parts = [cache[[index[p.name] for p in part]] for part in paths]
    else:
        encoder = create_baseline("TIPSV2", pretrained=False).to(DEVICE).eval()
        encoder.load_state_dict(torch.load(ROOT / "weights" / "TIPSV2.pt", map_location="cpu", weights_only=True))
        parts = []
        with torch.inference_mode(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            for part in paths:
                images = load_original_images(part, is_dual=False)
                parts.append(torch.cat([encoder.extract_features(x.permute(0, 3, 1, 2).float() / 255).float()
                                        for x in images.split(16)]))
    mean = parts[0].mean(0)
    scale = parts[0].std(0).clamp_min(1e-4)
    return tuple((part - mean) / scale for part in parts)


def fit_original(method, features, labels, seed, epochs, swin_weights=None, *, calibration_indices=None,
                 micro_batch=None):
    train_x, val_x, test_x = features
    train_y, val_y, test_y = labels
    n_bins = train_y.shape[1]
    torch.manual_seed(seed)
    if method == "Dual-LDL":
        model = DualLDLNetwork(n_bins).to(DEVICE, memory_format=torch.channels_last)
        batch, lr = 64, 1e-3
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, amsgrad=True)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    elif method == "H-ARN":
        torch.backends.mha.set_fastpath_enabled(False)
        model = HARNNetwork(n_bins, weights=swin_weights).to(DEVICE)
        batch, lr = 16, 1e-5
        if micro_batch is not None:
            model.backbone.set_grad_checkpointing(True)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4,
                                      fused=DEVICE.type == "cuda")
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    else:
        model = CDLLDNetwork(train_x.shape[1], n_bins).to(DEVICE)
        batch = 50
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-5)
        scheduler = None

    channel_mean = torch.tensor((0.485, 0.456, 0.406), device=DEVICE).view(1, 3, 1, 1)
    channel_std = torch.tensor((0.229, 0.224, 0.225), device=DEVICE).view(1, 3, 1, 1)

    def predict(inputs):
        inputs = inputs.to(DEVICE, non_blocking=True)
        if method != "CDL":
            if model.training and method == "Dual-LDL":
                mirror = torch.rand(len(inputs), device=DEVICE) < 0.5
                inputs = torch.where(mirror[:, None, None, None], inputs.flip(2), inputs)
            inputs = (inputs.permute(0, 3, 1, 2).float() / 255 - channel_mean) / channel_std
        with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda" and method != "CDL"):
            return model(inputs)

    @torch.no_grad()
    def probabilities(inputs):
        return torch.cat([model.probabilities(predict(x)) for x in inputs.split(micro_batch or batch)])

    best = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        began = perf_counter()
        model.train()
        assignment = torch.randperm(len(train_x), device=DEVICE)
        for ids in assignment.split(batch):
            optimizer.zero_grad(set_to_none=True)
            micro_losses = []
            for chunk in ids.split(micro_batch or batch):
                x = train_x[chunk.to(train_x.device)]
                loss = model.loss(predict(x), train_y[chunk]) * (len(chunk) / len(ids))
                loss.backward()
                micro_losses.append(loss.detach())
            if not torch.stack(micro_losses).isfinite().all().item():
                raise FloatingPointError(f"{method} training produced a nonfinite loss")
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        model.eval()
        val_p = probabilities(val_x)
        val_emd = float((val_p.cumsum(1) - val_y.cumsum(1)).square().mean(1).sqrt().mean())
        if val_emd < best:
            best, best_epoch = val_emd, epoch
            best_state = {name: param.detach().cpu().clone() for name, param in model.state_dict().items()}
        print(f"{method} seed={seed} epoch={epoch}/{epochs} val_emd={val_emd:.5f} seconds={perf_counter()-began:.1f}", flush=True)
    model.load_state_dict(best_state)
    prediction = probabilities(test_x)
    if calibration_indices is not None:
        indices = torch.as_tensor(calibration_indices, device=train_x.device, dtype=torch.long)
        return best_epoch, (probabilities(train_x[indices]), probabilities(val_x), prediction)
    scores, _ = metrics(prediction, test_y)
    if method == "H-ARN":
        with torch.no_grad():
            gaussian = torch.cat([predict(x) for x in test_x.split(batch)])
        expected = (test_y @ torch.arange(1, n_bins + 1, device=DEVICE, dtype=test_y.dtype)).cpu().numpy()
        score = gaussian[:, 0].cpu().numpy()
        scores.update(native_pearson=pearsonr(score, expected).statistic, native_mae=np.abs(score - expected).mean())
    return best_epoch, scores


def run_original(args):
    epochs = args.original_epochs or {"Dual-LDL": 90, "CDL": 20, "H-ARN": 30}[args.original]
    output = TABLE_ROOT / f"original_{args.original.lower()}_seed_metrics.csv"
    previous = pd.read_csv(output) if output.exists() else pd.DataFrame()
    completed = set()
    if not previous.empty:
        same_run = (previous.dataset == args.dataset) & (previous.epochs == epochs) & (previous.fold == args.fold)
        completed = set(previous.loc[same_run, "seed"])
    pending = [seed for seed in args.seeds if seed not in completed]
    if not pending:
        print(f"{args.dataset} {args.original}: all requested seeds already evaluated", flush=True)
        return
    paths, labels = original_dataset(args.dataset, args.fold)
    print(args.dataset, [len(part) for part in paths], args.original, flush=True)
    features = cdl_features(args.dataset, paths) if args.original == "CDL" else tuple(
        load_original_images(part, args.original == "Dual-LDL") for part in paths
    )
    for seed in pending:
        best_epoch, values = fit_original(args.original, features, labels, seed, epochs, args.swin_weights)
        row = dict(dataset=args.dataset, fold=args.fold, method=args.original, seed=seed,
                   epochs=epochs, best_epoch=best_epoch, n=len(labels[-1]), **values)
        print(row, flush=True)
        previous = pd.concat([previous, pd.DataFrame([row])], ignore_index=True)
        previous.to_csv(output, index=False, float_format="%.8f")


def run_frozen_encoders(args):
    paths, labels = original_dataset(args.dataset, args.fold)
    head_device = torch.device(args.head_device) if args.head_device else DEVICE
    train_y, val_y, test_y = [tensor.to(head_device) for tensor in labels]
    print(args.dataset, [len(part) for part in paths], args.encoders, flush=True)
    axis = torch.arange(1, train_y.shape[1] + 1, device=head_device, dtype=train_y.dtype)
    output = TABLE_ROOT / f"{args.dataset.lower()}_frozen_encoder_seed_metrics.csv"
    previous = pd.read_csv(output) if output.exists() else pd.DataFrame()
    images = None
    for method in args.encoders:
        existing_seeds = set()
        if not previous.empty:
            same_run = (previous.method == method) & (previous.fold == args.fold) & (previous.epochs == args.epochs)
            existing_seeds = set(previous.loc[same_run, "seed"])
        pending = set(args.seeds) - existing_seeds
        if not pending:
            continue
        if method == "TIPSV2" and args.dataset == "SCUT-FBP5500":
            names = sorted(path.name for part in paths for path in part)
            cached = load_features(names)
            index = {name: i for i, name in enumerate(names)}
            train_x, val_x, test_x = [cached[[index[path.name] for path in part]] for part in paths]
            del cached
        else:
            if images is None:
                images = [load_original_images(part, is_dual=False, size=336, device="cpu") for part in paths]
            encoder = create_baseline(method, pretrained=False).to(DEVICE).eval()
            state = torch.load(ROOT / "weights" / f"{method}.pt", map_location="cpu", weights_only=True)
            encoder.load_state_dict(state)
            del state
            parts = []
            with torch.inference_mode(), torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                for part in images:
                    parts.append(torch.cat([encoder.extract_features(x.to(DEVICE).permute(0, 3, 1, 2).float() / 255).float()
                                            for x in part.split(8)]))
            train_x, val_x, test_x = [part.clone() for part in parts]
            del encoder, parts
        train_x, val_x, test_x = [part.to(head_device) for part in (train_x, val_x, test_x)]
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{args.dataset} {method} extracted frozen features", flush=True)
        for seed in sorted(pending):
            torch.manual_seed(seed)
            head = nn.Sequential(nn.Dropout(0.10), nn.Linear(train_x.shape[1], len(axis))).to(head_device)
            optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=0.01)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=3e-5)
            best_emd = float("inf")
            best_epoch = 0
            for epoch in range(1, args.epochs + 1):
                head.train()
                for ids in torch.randperm(len(train_x), device=head_device).split(64):
                    optimizer.zero_grad(set_to_none=True)
                    logp = head(train_x[ids]).log_softmax(1)
                    target = train_y[ids]
                    pred = logp.exp()
                    nll = -(target * logp).sum(1).mean()
                    emd = (pred.cumsum(1) - target.cumsum(1)).square().mean(1).clamp_min(1e-8).sqrt().mean()
                    mean_loss = F.smooth_l1_loss(pred @ axis, target @ axis) / (len(axis) - 1)
                    (0.5 * nll + emd + mean_loss).backward()
                    optimizer.step()
                scheduler.step()
                head.eval()
                with torch.no_grad():
                    val_p = head(val_x).softmax(1)
                    val_emd = float((val_p.cumsum(1) - val_y.cumsum(1)).square().mean(1).sqrt().mean())
                if val_emd < best_emd:
                    best_emd, best_epoch = val_emd, epoch
                    selected = copy.deepcopy(head.state_dict())
                if epoch - best_epoch >= args.patience:
                    break
            head.load_state_dict(selected)
            with torch.no_grad():
                scores, _ = metrics(head(test_x).softmax(1), test_y)
            row = dict(dataset=args.dataset, fold=args.fold, method=method, seed=seed,
                       epochs=args.epochs, best_epoch=best_epoch, n=len(test_y), **scores)
            print(row, flush=True)
            previous = pd.concat([previous, pd.DataFrame([row])], ignore_index=True)
            previous.to_csv(output, index=False, float_format="%.8f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=2, choices=range(1, 6))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026, 3407, 777])
    parser.add_argument("--original", choices=("Dual-LDL", "CDL", "H-ARN"))
    parser.add_argument("--dataset", choices=("FaceScore", "SCUT-FBP5500", "MEBeauty"), default="SCUT-FBP5500")
    parser.add_argument("--original-epochs", type=int)
    parser.add_argument("--swin-weights", type=Path, help="Optional local Swin-L ImageNet-22K checkpoint")
    parser.add_argument("--encoders", nargs="+", choices=tuple(PAPERS))
    parser.add_argument("--controlled-methods", nargs="+", choices=METHODS, default=METHODS,
                        help="Train a subset of controlled-recovery methods and keep other recorded rows")
    parser.add_argument("--head-device", choices=("cpu", "cuda"), help="Device for fitting frozen encoder heads")
    args = parser.parse_args()
    if (len(set(args.seeds)) != len(args.seeds) or args.epochs < 1 or args.patience < 1
            or (args.original_epochs is not None and args.original_epochs < 1)):
        parser.error("Seeds must be unique and training budgets positive")
    if args.swin_weights is not None and not args.swin_weights.is_file():
        parser.error(f"Checkpoint was not found: {args.swin_weights}")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    TABLE_ROOT.mkdir(exist_ok=True, parents=True)
    if args.original:
        run_original(args)
        return
    if args.encoders:
        run_frozen_encoders(args)
        return
    votes = read_scut_ratings(SCUT_ROOT / "All_Ratings.xlsx")
    names = sorted(votes)
    ids = {name: i for i, name in enumerate(names)}
    x = load_features(names)
    train, val, test = split_photo_names(args.fold, names)
    tensors = [x[[ids[name] for name in group]] for group in (train, val, test)]
    mean = tensors[0].mean(0)
    std = tensors[0].std(0).clamp_min(1e-4)
    train_x, val_x, test_x = [(y - mean) / std for y in tensors]
    test_y = sparse_labels(test, votes, 0, 60)
    methods = tuple(dict.fromkeys(args.controlled_methods))
    if "SLSF" not in methods:
        parser.error("Controlled recovery requires SLSF as the paired reference")
    rows = []
    per_photo = {(count, method): [] for count in COUNTS for method in methods}
    for seed in args.seeds:
        for count in COUNTS:
            train_y = sparse_labels(train, votes, seed, count)
            val_y = sparse_labels(val, votes, seed, count)
            for method in methods:
                model, epoch = fit(method, train_x, train_y, val_x, val_y, count, seed, args.epochs, args.patience)
                with torch.inference_mode():
                    prediction = components(method, model, test_x)[0]
                values, emd = metrics(prediction, test_y)
                rows.append(dict(dataset="SCUT-FBP5500", fold=args.fold, seed=seed, count=count, method=method, epoch=epoch, **values))
                per_photo[count, method].append(emd)
            print(f"Completed seed {seed}, training ratings {count}, methods {len(methods)}", flush=True)
    frame = pd.DataFrame(rows)
    metrics_path = TABLE_ROOT / "scut_controlled_sparse_recovery.csv"
    if set(methods) != set(METHODS) and metrics_path.exists():
        previous = pd.read_csv(metrics_path)
        frame = pd.concat([previous, frame], ignore_index=True).drop_duplicates(
            ["dataset", "fold", "seed", "count", "method"], keep="last"
        )
    frame.to_csv(metrics_path, index=False)
    paired_intervals(per_photo, [method for method in methods if method != "SLSF"]).to_csv(
        TABLE_ROOT / "scut_paired_emd_intervals.csv", index=False
    )
    record = dict(dataset="SCUT-FBP5500", images=len(votes), raw_ratings=sum(len(v) for v in votes.values()), ratings_per_image=60, official_fold=args.fold, train_images=len(train), validation_images=len(val), test_images=len(test), score_levels="1-5", backbone=ENCODER, preprocess="frozen timm official TIPSv2 global 448x448 RGB, per-feature fit-only standardization", selection="minimum internal validation EMD with same k ratings", metric="mean per-photo RMS CDF error over 5 categories", mapping="10 SLSF states coarsened by adjacent pairs; probabilities and Dirichlet concentrations added before native supervision", seeds="/".join(map(str, args.seeds)), epochs=args.epochs, patience=args.patience, sampling="nested prefixes of independently permuted rater IDs per photo; full 60-rater official-test reference", source="https://github.com/HCIILAB/SCUT-FBP5500-Database-Release", license="Official package is restricted to non-commercial academic use; verify component source terms before publication")
    pd.DataFrame([record]).to_csv(TABLE_ROOT / "scut_dataset_summary.csv", index=False)
    print(frame.groupby(["method", "count"])[list(METRICS)].mean().round(5).to_string())
if __name__ == "__main__":
    main()
