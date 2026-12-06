from __future__ import annotations
import argparse
import copy
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset
from model import SparseLandauScoreField
from others import DistributionLoss, create_baseline, DualLDLHead, CDLHead, HARNHead

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "MEBeauty"
SCORE_ROOT = DATA_ROOT / "scores"
OUTPUT_ROOT = ROOT / "outputs" / "tables"
WEIGHT_ROOT = ROOT / "weights"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 16
IMAGE_SIZE = 336
TASK_METHODS = ("NIMA", "LDL", "CORAL", "OLDL", "Dual-LDL", "CDL", "H-ARN")
TASK_SEEDS = ("42", "123", "777", "2026", "3407")


def normalize_key(path_text: str) -> str:
    parts = [part for part in str(path_text).replace("\\", "/").split("/") if part and part != "."]
    return "/".join(parts[-3:])


def resolve_image_path(relative_path: str) -> Path:
    normalized = relative_path.lstrip("./").replace("\\", "/")
    candidates = [DATA_ROOT / normalized]
    marker = "cropped_images/images_crop_align_mtcnn/"
    if marker in normalized:
        suffix = normalized.split(marker, 1)[1]
        candidates.extend([DATA_ROOT / "cropped_images" / "images_crop_align_opencv" / suffix, DATA_ROOT / "original_images" / suffix])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def read_split_records(split_name: str) -> List[dict]:
    records = []
    split_path = SCORE_ROOT / f"{split_name}_2022.txt"
    for line in split_path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        relative_path, published_mean = line.rsplit(maxsplit=1)
        image_path = resolve_image_path(relative_path)
        records.append({"split": split_name, "relative_path": relative_path, "key": normalize_key(relative_path), "image_path": image_path, "published_mean": float(published_mean)})
    return records


def load_generic_ratings() -> Dict[str, List[int]]:
    frame = pd.read_excel(SCORE_ROOT / "generic_scores_all_2022.xlsx")
    rating_map: Dict[str, List[int]] = {}
    for _, row in frame.iterrows():
        image_key = normalize_key(row.get("path", ""))
        if not image_key:
            continue
        values = pd.to_numeric(row.iloc[3:], errors="coerce").to_numpy(dtype=np.float64)
        values = values[np.isfinite(values)]
        values = values[(values >= 1.0) & (values <= 10.0)]
        values = values[np.abs(values - np.rint(values)) < 1e-6]
        ratings = [int(value) for value in values]
        if image_key not in rating_map or len(ratings) > len(rating_map[image_key]):
            rating_map[image_key] = ratings
    return rating_map


def build_records(split: str = "test", rating_map=None) -> List[dict]:
    if rating_map is None:
        rating_map = load_generic_ratings()
    records = []
    for record in read_split_records(split):
        ratings = rating_map.get(record["key"], [])
        if not ratings or not record["image_path"].is_file():
            continue
        counts = np.bincount(np.asarray(ratings, dtype=np.int64) - 1, minlength=10).astype(np.float32)
        record["ratings"] = ratings
        record["target"] = counts / counts.sum()
        records.append(record)
    return records


class MEBeautyDataset(Dataset):
    def __init__(self, records: List[dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record["image_path"]) as image_file:
            image = image_file.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return tensor, torch.from_numpy(record["target"]), torch.tensor(record["published_mean"], dtype=torch.float32)


class FrozenEncoderTokenAdapter(torch.nn.Module):
    def __init__(self, encoder, input_size, mean, std):
        super().__init__()
        self.encoder = encoder
        self.embed_dim = int(encoder.num_features)
        self.global_only = True
        self.input_size = int(input_size)
        self.register_buffer("mean", mean.detach().clone())
        self.register_buffer("std", std.detach().clone())

    def get_intermediate_layers(self, x, n=3, return_class_token=True, norm=True):
        features = self.encoder(x)
        tokens = features.unsqueeze(1)
        return [(tokens, features) for _ in range(3)]

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self


def load_slsf() -> SparseLandauScoreField:
    tip = create_baseline("TIPSV2", pretrained=False, freeze_backbone=True, dropout=0.0).to(DEVICE)
    adapter = FrozenEncoderTokenAdapter(tip.backbone, tip.input_size, tip.mean, tip.std)
    model = SparseLandauScoreField(pretrained=False, backbone=adapter, dropout=0.10, train_last_stage=False, width=24, prior_mix=0.0, use_entropy=False, use_high_resolution=False, scales=(224,), grid_side=16, use_evidence_head=True, evidence_base=0.1, use_global_token=True).to(DEVICE)
    checkpoint = torch.load(WEIGHT_ROOT / "ours.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    return model


def load_task_baseline(method: str) -> torch.nn.Module:
    if method == "Dual-LDL":
        return DualLDLHead(768, min_score=1.0, max_score=10.0, interval=0.1).to(DEVICE).eval()
    if method == "CDL":
        return CDLHead(768, n_bins=10).to(DEVICE).eval()
    if method == "H-ARN":
        return HARNHead(768, n_bins=10, token_count=49, token_dim=64, num_heads=8).to(DEVICE).eval()
    model = create_baseline(method, pretrained=False, freeze_backbone=True, dropout=0.10).to(DEVICE)
    model.eval()
    return model


@torch.inference_mode()
def extract_tip_features(model, loader) -> torch.Tensor:
    features = []
    for images, _, _ in loader:
        images = images.to(DEVICE, non_blocking=True)
        features.append(model.extract_features(images).float().cpu())
    return torch.cat(features)


@torch.inference_mode()
def predict_slsf(model, loader) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    predictions, targets, means = [], [], []
    for images, target, published_mean in loader:
        images = images.to(DEVICE, non_blocking=True)
        output = model(images)
        log_probs = output[0] if isinstance(output, tuple) else output
        predictions.append(log_probs.exp().float().cpu().numpy())
        targets.append(target.numpy())
        means.append(published_mean.numpy())
    return np.concatenate(predictions), np.concatenate(targets), np.concatenate(means)


@torch.inference_mode()
def predict_new_task_head(model, features: torch.Tensor, method: str) -> np.ndarray:
    parts = []
    for start in range(0, len(features), BATCH_SIZE):
        batch = features[start:start + BATCH_SIZE].to(DEVICE, non_blocking=True)
        if method == "Dual-LDL":
            parts.append(model.aggregate_ratings(model(batch)).float().cpu())
        elif method == "CDL":
            parts.append(model(batch).float().cpu())
        elif method == "H-ARN":
            mean, logvar = model(batch)
            parts.append(model.distribution(mean, logvar, min_score=1.0, max_score=10.0).float().cpu())
        else:
            raise ValueError(f"unknown new task head: {method}")
    return torch.cat(parts).numpy()


def evaluate(predictions: np.ndarray, targets: np.ndarray, published_means: np.ndarray) -> dict:
    probabilities = np.clip(predictions.astype(np.float64), 1e-12, None)
    probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    targets = np.clip(targets.astype(np.float64), 0.0, None)
    targets = targets / targets.sum(axis=1, keepdims=True)
    bins = np.arange(1, 11, dtype=np.float64)
    predicted_means = probabilities @ bins
    target_means = targets @ bins
    cdf_error = np.cumsum(probabilities, axis=1) - np.cumsum(targets, axis=1)
    rho_native = spearmanr(predicted_means, target_means).statistic
    rho_published = spearmanr(predicted_means, published_means).statistic
    return {"emd_native": float(np.sqrt(np.square(cdf_error).mean(axis=1)).mean()), "mae_native": float(np.abs(predicted_means - target_means).mean()), "nll_native": float(-(targets * np.log(probabilities)).sum(axis=1).mean()), "spearman_native": float(rho_native), "mae_published_mean": float(np.abs(predicted_means - published_means).mean()), "spearman_published_mean": float(rho_published), "mean_prediction": float(predicted_means.mean()), "mean_target_native": float(target_means.mean()), "mean_published": float(published_means.mean())}


def train_slsf(epochs: int, patience: int, seeds: list[int]) -> None:
    from scut_experiment import CachedEncoder

    rating_map = load_generic_ratings()
    splits = [build_records(split, rating_map) for split in ("train", "val", "test")]
    if tuple(map(len, splits)) != (1765, 225, 530):
        raise ValueError("Unexpected number of usable MEBeauty records")
    encoder = create_baseline("TIPSV2", pretrained=False, freeze_backbone=True, dropout=0.0).to(DEVICE).eval()
    encoder.load_state_dict(torch.load(WEIGHT_ROOT / "TIPSV2.pt", map_location="cpu", weights_only=True))
    features = []
    for records in splits:
        loader = DataLoader(MEBeautyDataset(records), batch_size=BATCH_SIZE, pin_memory=DEVICE.type == "cuda")
        features.append(extract_tip_features(encoder, loader).to(DEVICE))
    del encoder
    train_x, val_x, test_x = features
    train_y, val_y, test_y = [torch.from_numpy(np.stack([r["target"] for r in part])).to(DEVICE) for part in splits]
    counts = torch.tensor([len(r["ratings"]) for r in splits[0]], dtype=torch.float32, device=DEVICE)
    prior = (train_y * counts[:, None]).sum(dim=0) / counts.sum()
    published = np.array([r["published_mean"] for r in splits[2]])
    loss_fn = DistributionLoss(
        prior=prior, dm_weight=0.02, ce_weight=0.50, emd_weight=1.0,
        mean_weight=1.0, rank_weight=0.20, rank_temperature=0.30, rdrop_weight=0.02,
        tail_weight=0.05, target_smoothing=0.35, entropy_weight=0.02,
        count_weight_power=0.25, count_weight_max=1.5, spread_weight=0.05,
        field_smooth_weight=0.002,
    ).to(DEVICE)
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = SparseLandauScoreField(
            pretrained=False, backbone=CachedEncoder(), width=24, dropout=0.10,
            prior_mix=0.0, evidence_base=0.1,
        ).to(DEVICE)
        model.set_prior(prior)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=0.035)
        best_emd = float("inf")
        best_epoch = 0
        for epoch in range(1, epochs + 1):
            model.train()
            for idx in torch.randperm(len(train_x), device=DEVICE).split(256):
                optimizer.zero_grad(set_to_none=True)
                logp, alpha = model.forward_from_features(train_x[idx], return_pair=True)
                loss = loss_fn(logp, train_y[idx], counts[idx], alpha)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                prob = model.forward_from_features(val_x)[0].exp()
                val_emd = (prob.cumsum(1) - val_y.cumsum(1)).square().mean(1).sqrt().mean().item()
            if val_emd < best_emd:
                best_emd, best_epoch = val_emd, epoch
                selected = copy.deepcopy(model.state_dict())
            if epoch - best_epoch >= patience:
                break
        model.load_state_dict(selected)
        with torch.inference_mode():
            prob = model.forward_from_features(test_x)[0].exp().cpu().numpy()
        test = evaluate(prob, test_y.cpu().numpy(), published)
        rows.append(dict(model="SLSF", seed=seed, best_epoch=best_epoch, **{
            metric: test[f"{metric}_native"] for metric in ("emd", "mae", "nll", "spearman")
        }))
        print(rows[-1], flush=True)
    seed_path = OUTPUT_ROOT / "mebeauty_trained_seed_metrics.csv"
    existing = pd.read_csv(seed_path) if seed_path.exists() else pd.DataFrame()
    results = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True).drop_duplicates(
        ["model", "seed"], keep="last"
    )
    results.to_csv(seed_path, index=False, float_format="%.8f")
    summary = results.groupby("model", sort=False).agg(
        seeds=("seed", "size"), test_photos=("seed", lambda _: len(test_y)),
        **{metric: (metric, "mean") for metric in ("emd", "mae", "nll", "spearman")},
        **{f"{metric}_std": (metric, "std") for metric in ("emd", "mae", "nll", "spearman")},
    ).reset_index()
    summary.to_csv(OUTPUT_ROOT / "mebeauty_trained_summary.csv", index=False, float_format="%.8f")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train-slsf", action="store_true")
    modes.add_argument("--zero-shot-slsf-only", action="store_true",
                       help="Refresh SLSF with the FaceScore checkpoint and retain existing task-head results")
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(map(int, TASK_SEEDS)))
    args = parser.parse_args()
    if args.train_slsf:
        train_slsf(args.epochs, args.patience, args.seeds)
        return
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"MEBeauty directory was not found: {DATA_ROOT}")
    records = build_records()
    if len(records) < 100:
        raise RuntimeError(f"Too few usable MEBeauty test records: {len(records)}")
    dataset = MEBeautyDataset(records)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=DEVICE.type == "cuda")
    rows = []
    full_model = load_slsf()
    full_predictions, targets, published_means = predict_slsf(full_model, loader)
    full_row = {"dataset": "MEBeauty", "split": "test_2022", "evaluation": "zero_shot_external", "model": "SLSF", "n_images": len(records), "n_total_ratings": int(sum(len(record["ratings"]) for record in records)), "checkpoint": str(WEIGHT_ROOT / "ours.pt")}
    full_row.update(evaluate(full_predictions, targets, published_means))
    rows.append(full_row)
    del full_model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    if args.zero_shot_slsf_only:
        output = OUTPUT_ROOT / "mebeauty_summary.csv"
        previous = pd.read_csv(output)
        if set(previous.model) != {"SLSF", *(f"TIPSV2+{method}-style" for method in TASK_METHODS)}:
            raise ValueError("The saved MEBeauty task-head comparison is incomplete")
        result = pd.concat([pd.DataFrame(rows), previous.loc[previous.model.ne("SLSF")]], ignore_index=True)
        result.to_csv(output, index=False, encoding="utf-8-sig", float_format="%.8f")
        print(pd.DataFrame(rows).to_string(index=False))
        return
    tip_encoder = create_baseline("TIPSV2", pretrained=False, freeze_backbone=True, dropout=0.0).to(DEVICE)
    tip_encoder.load_state_dict(torch.load(WEIGHT_ROOT / "TIPSV2.pt", map_location="cpu", weights_only=True), strict=True)
    tip_features = extract_tip_features(tip_encoder, loader)
    del tip_encoder
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    for method in TASK_METHODS:
        model = load_task_baseline(method)
        seed_predictions = []
        checkpoint_names = []
        for seed in TASK_SEEDS:
            checkpoint_path = WEIGHT_ROOT / f"{method}_{seed}.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if method in ("NIMA", "LDL", "CORAL", "OLDL"):
                model.head.load_state_dict(checkpoint["head"], strict=True)
            else:
                model.load_state_dict(checkpoint, strict=True)
            model.eval()
            parts = []
            for start in range(0, len(tip_features), BATCH_SIZE):
                features = tip_features[start:start + BATCH_SIZE].to(DEVICE, non_blocking=True)
                with torch.inference_mode():
                    if method in ("NIMA", "LDL", "CORAL", "OLDL"):
                        parts.append(model.forward_from_features(features).exp().float().cpu())
                    else:
                        parts.append(torch.from_numpy(predict_new_task_head(model, features.detach().cpu(), method)).float())
            seed_predictions.append(torch.cat(parts).numpy())
            checkpoint_names.append(str(checkpoint_path))
        predictions = np.mean(np.stack(seed_predictions, axis=0), axis=0)
        output_name = method
        row = {"dataset": "MEBeauty", "split": "test_2022", "evaluation": "zero_shot_external_five_seed_ensemble", "model": f"TIPSV2+{output_name}-style", "n_images": len(records), "n_total_ratings": int(sum(len(record["ratings"]) for record in records)), "checkpoint": ";".join(checkpoint_names)}
        row.update(evaluate(predictions, targets, published_means))
        rows.append(row)
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUT_ROOT / "mebeauty_summary.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    protocol = pd.DataFrame([{ "dataset": "MEBeauty", "source": "https://github.com/fbplab/MEBeauty-database", "commit": "7b849562ee92d99d34d56afa2ebe85e5075f9b20", "split": "test_2022", "listed_images": len(read_split_records("test")), "usable_images": len(records), "unavailable_images": len(read_split_records("test")) - len(records), "total_ratings": int(sum(len(record["ratings"]) for record in records)), "rating_file": "scores/generic_scores_all_2022.xlsx", "image_root": "MTCNN crop with OpenCV/original fallback", "target_definition": "integer individual generic ratings from the official workbook, converted to 10-bin histograms", "license_note": "Non-commercial research only. The repository terms prohibit commercial use and redistribution." }])
    protocol.to_csv(OUTPUT_ROOT / "mebeauty_protocol.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.6f}"))
    print(f"saved {OUTPUT_ROOT / 'mebeauty_summary.csv'}")
    print(f"saved {OUTPUT_ROOT / 'mebeauty_protocol.csv'}")


if __name__ == "__main__":
    main()


