"""Recent open-source visual encoder baselines (2025-2026), adapted to 10-bin attractiveness distributions.
All backbones come from timm>=1.0.30 and retain their released pretrained architecture and weights.
Only the image-to-10-bin downstream prediction head and loss are task adaptations.
Input: RGB/RGB+mask float tensor [B,3/4,H,W] in [0,1]. Output: log probabilities [B,10].
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
PAPERS = {
    "EUPE": {"year": 2026, "venue": "arXiv 2026", "paper": "Efficient Universal Perception Encoder", "url": "https://arxiv.org/abs/2603.22387", "model": "vit_small_patch16_dinov3_qkvb.eupe_lvd1689m", "checkpoint": "https://huggingface.co/timm/vit_small_patch16_dinov3_qkvb.eupe_lvd1689m", "size": 256, "pool": "token"},
    "TIPSV2": {"year": 2026, "venue": "CVPR 2026", "paper": "TIPSv2: Advancing Vision-Language Pretraining with Enhanced Patch-Text Alignment", "url": "https://arxiv.org/abs/2604.12012", "model": "vit_base_patch14_reg1_tipsv2.webli", "checkpoint": "https://huggingface.co/timm/vit_base_patch14_reg1_tipsv2.webli", "size": 448},
    "QWEN35": {"year": 2026, "venue": "Qwen3.5 release 2026", "paper": "Qwen3.5: Towards Native Multimodal Agents (visual tower)", "url": "https://qwen.ai/blog?id=qwen3.5", "model": "qwen3_vit_88m.qwen3_5_0_8b", "checkpoint": "https://huggingface.co/timm/qwen3_vit_88m.qwen3_5_0_8b", "size": 256},
    "MOBILECLIP2": {"year": 2025, "venue": "TMLR 2025", "paper": "MobileCLIP2: Improving Multi-Modal Reinforced Training", "url": "https://arxiv.org/abs/2508.20691", "model": "fastvit_mci0.apple_mclip2_dfndr2b", "checkpoint": "https://huggingface.co/timm/fastvit_mci0.apple_mclip2_dfndr2b", "size": 256},
    "PECORE": {"year": 2025, "venue": "2025 research release", "paper": "Perception Encoder (PE-Core)", "url": "https://github.com/facebookresearch/perception_models", "model": "vit_pe_core_small_patch16_384.fb", "checkpoint": "https://huggingface.co/timm/vit_pe_core_small_patch16_384.fb", "size": 384},
    "IFORMER": {"year": 2025, "venue": "ICLR 2025", "paper": "iFormer: Integrating ConvNet and Transformer for Mobile Application", "url": "https://huggingface.co/docs/timm/main/models/iformer", "model": "iformer_m.in1k", "checkpoint": "https://huggingface.co/timm/iformer_m.in1k", "size": 224},
}
METHODS = tuple(PAPERS.keys())
TASK_BASELINE_METHODS = ('NIMA','LDL','CORAL','OLDL')
TASK_BASELINE_BACKBONE = 'TIPSV2'
TASK_BASELINE_ALIASES = {'ORDINAL_LDL':'OLDL'}
class CoralLayer(nn.Module):
    def __init__(self,size_in,num_classes=10,preinit_bias=True):
        super().__init__()
        self.in_features=int(size_in)
        self.out_features=int(num_classes-1)
        self.coral_weights=nn.Linear(self.in_features,1,bias=False)
        if preinit_bias:
            bias=torch.arange(self.out_features,0,-1,dtype=torch.float32)/(self.out_features)
        else:
            bias=torch.zeros(self.out_features,dtype=torch.float32)
        self.coral_bias=nn.Parameter(bias)
    def forward(self,x):
        return self.coral_weights(x)+self.coral_bias


class DualLDLHead(nn.Module):
    """Dual-label distribution head from Liu et al. (2025).

    The original network uses MobileNetV2 and a 0.1-spaced Laplace
    attractiveness distribution.  This feature adapter preserves the original
    forty/ninety-bin supervision and the rating-distribution aggregation while
    allowing the existing frozen visual features to be reused consistently
    across datasets.
    """
    def __init__(self, feature_dim, min_score=1.0, max_score=5.0, interval=0.1):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.min_score = float(min_score)
        self.max_score = float(max_score)
        self.interval = float(interval)
        self.n_intervals = int(round((self.max_score - self.min_score) / self.interval))
        self.n_bins = int(round(self.max_score - self.min_score)) + 1
        self.logits = nn.Linear(self.feature_dim, self.n_intervals)
        nn.init.zeros_(self.logits.weight)
        nn.init.zeros_(self.logits.bias)
        centers = self.min_score + (torch.arange(self.n_intervals, dtype=torch.float32) + 0.5) * self.interval
        self.register_buffer("interval_centers", centers)
        mapping = []
        for index in range(self.n_intervals):
            midpoint = float(centers[index])
            nearest = int(round(midpoint - self.min_score))
            mapping.append(max(0, min(self.n_bins - 1, nearest)))
        self.register_buffer("interval_to_bin", torch.tensor(mapping, dtype=torch.long))

    def forward(self, features):
        weights = torch.sigmoid(self.logits(features).float())
        return weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)

    def aggregate_ratings(self, interval_probs):
        result = torch.zeros(interval_probs.shape[0], self.n_bins, device=interval_probs.device, dtype=interval_probs.dtype)
        return result.scatter_add(1, self.interval_to_bin.view(1, -1).expand(interval_probs.shape[0], -1), interval_probs)

    def predicted_score(self, interval_probs):
        return (interval_probs * self.interval_centers.to(interval_probs)).sum(dim=1)

    @staticmethod
    def laplace_target(mean, std, min_score, max_score, interval):
        n_intervals = int(round((max_score - min_score) / interval))
        edges = min_score + torch.arange(n_intervals + 1, device=mean.device, dtype=mean.dtype) * interval
        scale = std.clamp_min(0.05) / math.sqrt(2.0)
        def cdf(value):
            delta = value.view(1, -1) - mean.view(-1, 1)
            return torch.where(delta < 0, 0.5 * torch.exp(delta / scale.view(-1, 1)), 1.0 - 0.5 * torch.exp(-delta / scale.view(-1, 1)))
        target = cdf(edges[1:]) - cdf(edges[:-1])
        target = target.clamp_min(0.0)
        return target / target.sum(dim=1, keepdim=True).clamp_min(1e-8)


class CDLHead(nn.Module):
    """CDL-LD evidence head with the official Dirichlet-AMSE objective."""
    def __init__(self, feature_dim, n_bins=10, hidden_dim=None):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.n_bins = int(n_bins)
        hidden_dim = int(hidden_dim or min(256, max(64, self.feature_dim // 2)))
        self.classifier = nn.Sequential(nn.Linear(self.feature_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, self.n_bins), nn.Softplus())
        for module in self.classifier:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, features, return_concentration=False):
        evidence = self.classifier(features.float())
        alpha = evidence + 1.0
        probs = alpha / alpha.sum(dim=1, keepdim=True).clamp_min(1e-8)
        if return_concentration:
            background = self.n_bins / alpha.sum(dim=1, keepdim=True).clamp_min(1e-8)
            return probs, alpha, background
        return probs

    @staticmethod
    def amse(probs, alpha, target):
        concentration = alpha.sum(dim=1, keepdim=True).clamp_min(1e-8)
        variance = alpha * (concentration - alpha) / (concentration.square() * (concentration + 1.0))
        return ((target - probs).square() + variance).sum(dim=1).mean()


class HARNHead(nn.Module):
    """Scaled H-ARN relational module with Gaussian score supervision.

    H-ARN's published backbone produces 49 tokens and applies eight-head global
    relational attention before a two-parameter Gaussian head.  The adapter
    keeps this relational module and Gaussian NLL while consuming cached visual
    features, so the same controlled feature protocol can be used for every
    dataset in this manuscript.
    """
    def __init__(self, feature_dim, n_bins=10, token_count=49, token_dim=64, num_heads=8,
                 spatial_tokens=False):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.n_bins = int(n_bins)
        self.token_count = int(token_count)
        self.token_dim = int(token_dim)
        self.tokenizer = nn.Linear(self.feature_dim, self.token_dim if spatial_tokens
                                   else self.token_count * self.token_dim)
        self.position = nn.Parameter(torch.zeros(1, self.token_count, self.token_dim))
        self.norm1 = nn.LayerNorm(self.token_dim)
        self.attn = nn.MultiheadAttention(self.token_dim, int(num_heads), batch_first=True, dropout=0.0)
        self.norm2 = nn.LayerNorm(self.token_dim)
        self.mlp = nn.Sequential(nn.Linear(self.token_dim, self.token_dim * 4), nn.GELU(), nn.Linear(self.token_dim * 4, self.token_dim))
        self.gaussian = nn.Linear(self.token_dim, 2)
        nn.init.normal_(self.position, std=0.02)

    def forward(self, features):
        tokens = self.tokenizer(features.float()).view(-1, self.token_count, self.token_dim) + self.position
        query = self.norm1(tokens)
        attended, _ = self.attn(query, query, query, need_weights=False)
        tokens = tokens + attended
        tokens = tokens + self.mlp(self.norm2(tokens))
        params = self.gaussian(tokens.mean(dim=1))
        mean = params[:, :1]
        logvar = params[:, 1:2].clamp(-6.0, 4.0)
        return mean, logvar

    @staticmethod
    def gaussian_nll(mean, logvar, target_mean):
        return 0.5 * (torch.exp(-logvar) * (target_mean.view(-1, 1) - mean).square() + logvar).mean()

    def distribution(self, mean, logvar, min_score=1.0, max_score=10.0):
        device, dtype = mean.device, mean.dtype
        bins = torch.arange(min_score, max_score + 1.0, device=device, dtype=dtype)
        sigma = torch.exp(0.5 * logvar).clamp_min(1e-3)
        upper = (bins + 0.5 - mean) / sigma
        lower = (bins - 0.5 - mean) / sigma
        cdf_upper = 0.5 * (1.0 + torch.erf(upper / math.sqrt(2.0)))
        cdf_lower = 0.5 * (1.0 + torch.erf(lower / math.sqrt(2.0)))
        probs = cdf_upper - cdf_lower
        probs[:, 0] += cdf_lower[:, 0]
        probs[:, -1] += 1.0 - cdf_upper[:, -1]
        return probs.clamp_min(1e-8) / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)


class RankInfoHead(nn.Module):
    """Rank-Info-Net's rank branch, LDL branch and adaptive mixing on frozen features."""

    def __init__(self, feature_dim, bins):
        super().__init__()
        self.bins = bins
        self.subdivisions = 8
        width = bins * self.subdivisions
        self.classifier = nn.Linear(feature_dim, width)
        self.ranker = nn.Sequential(nn.Linear(feature_dim, 128), nn.GELU(), nn.Dropout(.1),
                                    nn.Linear(128, width))
        self.weight = nn.Sequential(nn.Linear(feature_dim, 128), nn.GELU(), nn.Dropout(.1),
                                    nn.Linear(128, width), nn.Sigmoid())
        self.register_buffer("axis", torch.linspace(1, bins, width))

    def probabilities(self, logits):
        return logits.softmax(1).unflatten(1, (self.bins, self.subdivisions)).sum(2)

    def forward(self, features, target=None):
        classifier = self.classifier(features)
        rank = self.ranker(features)
        mix = self.weight(features)
        logits = mix * classifier + (1 - mix) * rank
        if target is None:
            return self.probabilities(logits)

        levels = torch.arange(1, self.bins + 1, device=features.device, dtype=features.dtype)
        mean = target @ levels
        distance = (self.axis - mean[:, None]).abs()
        ordered_bins = distance[:, :, None] + .001 < distance[:, None, :]
        near_mean = distance <= 1.5
        pairs = ordered_bins & near_mean[:, :, None] & near_mean[:, None, :]
        within = F.softplus(rank[:, None, :] - rank[:, :, None])
        within = (within * pairs).sum() / pairs.sum().clamp_min(1)
        rank_score = rank.softmax(1) @ self.axis
        ordered_images = mean[:, None] > mean[None, :] + 1.e-6
        between = F.softplus(rank_score[None, :] - rank_score[:, None])
        between = (between * ordered_images).sum() / ordered_images.sum().clamp_min(1)
        return (within + between + F.smooth_l1_loss(logits.softmax(1) @ self.axis, mean)
                + (self.probabilities(classifier) - target).norm(dim=1).mean())


class CLOCHead(nn.Module):
    """Train the ordinal contrastive head on frozen image descriptors."""

    def __init__(self, feature_dim, bins):
        super().__init__()
        self.embedding = nn.Sequential(nn.Dropout(.1), nn.Linear(feature_dim, 96), nn.GELU(),
                                       nn.Linear(96, 64))
        self.classifier = nn.Linear(64, bins)
        self.margins = nn.Parameter(torch.empty(bins - 1).uniform_(.5, 1.))

    def forward(self, features, target=None):
        vectors = F.normalize(self.embedding(features), dim=1)
        logits = self.classifier(vectors)
        if target is None:
            return logits.softmax(1)
        # Rounding the panel mean supplies CLOC's discrete order label. The histogram
        # remains the classifier's supervision for predicting unseen individual votes.
        axis = torch.arange(target.shape[1], device=target.device, dtype=target.dtype)
        rank = (target @ axis).round().long()
        same = rank[:, None] == rank[None, :]
        positive = same & ~torch.eye(len(rank), dtype=torch.bool, device=rank.device)
        cumulative = F.pad(F.softplus(self.margins).cumsum(0), (1, 0))
        distance = (cumulative[rank, None] - cumulative[None, rank]).abs()
        cosine = vectors @ vectors.T
        triplets = positive[:, :, None] & ~same[:, None, :]
        violations = F.relu((cosine + distance)[:, None, :] - cosine[:, :, None])
        contrastive = (violations * triplets).sum() / triplets.sum().clamp_min(1)
        return -(target * logits.log_softmax(1)).sum(1).mean() + contrastive


class ConOrdEmbedding(nn.Module):
    """ConOrd affinity/disparity objective with a trainable center for each rank."""

    def __init__(self, feature_dim, bins):
        super().__init__()
        self.encoder = nn.Sequential(nn.Dropout(.12), nn.Linear(feature_dim, 128), nn.GELU(),
                                     nn.Linear(128, 64))
        self.centers = nn.Parameter(torch.randn(bins, 64) * .02)

    def forward(self, features):
        return F.normalize(self.encoder(features), dim=1)

    def objective(self, features, rank):
        vectors = self(torch.cat((features, features)))
        rank = rank.repeat(2)
        gaps = (rank[:, None] - rank[None, :]).float().square()
        similarity = -torch.cdist(vectors, vectors).square() / .1
        nonself = ~torch.eye(len(rank), dtype=torch.bool, device=rank.device)
        affinity = (similarity - (gaps + .01).log()).masked_fill(~nonself, -torch.inf)
        disparity = (similarity + gaps.clamp_min(1.e-9).log()).masked_fill(~nonself, -torch.inf)
        normalizer = (affinity.logsumexp(1) - disparity.logsumexp(1))
        center = (vectors - self.centers[rank]).norm(dim=1).mean()
        return -normalizer.mean() + center


class DualLDLNetwork(nn.Module):
    """MobileNetV2 and the released dual-label distribution objective."""

    def __init__(self, n_bins):
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        super().__init__()
        self.backbone = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        self.backbone.classifier = nn.Dropout(0.2)
        self.head = DualLDLHead(1280, max_score=n_bins)
        self.head.logits.reset_parameters()

    def forward(self, images):
        return self.head(self.backbone(images))

    def loss(self, interval, target):
        axis = torch.arange(1, self.head.n_bins + 1, device=target.device, dtype=target.dtype)
        mean = target @ axis
        std = (target * (axis - mean[:, None]).square()).sum(1).sqrt()
        edges = self.head.min_score + self.head.interval * torch.arange(
            self.head.n_intervals + 1, device=target.device, dtype=target.dtype
        )
        delta = (edges - mean[:, None]) / (std[:, None].clamp_min(1e-3) / math.sqrt(2))
        cdf = 0.5 + 0.5 * delta.sign() * (-torch.expm1(-delta.abs()))
        laplace = F.normalize(cdf.diff(dim=1).clamp_min(1e-15).sigmoid(), p=1, dim=1)
        score_error = (self.head.predicted_score(interval) - mean).abs()
        return (
            torch.linalg.vector_norm(interval - laplace, dim=1).mean()
            + torch.linalg.vector_norm(self.probabilities(interval) - target, dim=1).mean()
            + score_error.expm1().sum()
        )

    def probabilities(self, interval):
        return self.head.aggregate_ratings(interval)


class CDLLDNetwork(nn.Module):
    """Single-view CDL-LD: one affine map from an input descriptor to evidence."""

    def __init__(self, feature_dim, n_bins):
        super().__init__()
        self.evidence = nn.Linear(feature_dim, n_bins)
        self.n_bins = n_bins
        nn.init.normal_(self.evidence.weight, std=1.0)
        nn.init.zeros_(self.evidence.bias)

    def forward(self, features):
        return F.softplus(self.evidence(features)).float() + 1

    def loss(self, alpha, target):
        return CDLHead.amse(self.probabilities(alpha), alpha, target)

    def probabilities(self, alpha):
        return alpha / alpha.sum(1, keepdim=True)

    def background_concentration(self, alpha):
        return self.n_bins / alpha.sum(1)


class HARNNetwork(nn.Module):
    """ImageNet-22K Swin-Large with attention over its 49 spatial tokens."""

    def __init__(self, n_bins, weights=None, pretrained=True):
        super().__init__()
        timm = ensure_timm()
        weight_config = {"file": str(weights)} if weights else None
        self.backbone = timm.create_model(
            "swin_large_patch4_window7_224.ms_in22k", pretrained=pretrained, num_classes=0,
            pretrained_cfg_overlay=weight_config,
        )
        width = self.backbone.num_features
        self.position = nn.Parameter(torch.empty(1, 49, width))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.relation = nn.TransformerEncoderLayer(
            width, nhead=8, dim_feedforward=width * 4, activation="gelu",
            dropout=0.0, batch_first=True,
        )
        self.gaussian = nn.Linear(width, 2)
        self.n_bins = n_bins

    def forward(self, images):
        spatial = self.backbone.forward_features(images)
        tokens = spatial.flatten(1, 2) + self.position.to(spatial)
        return self.gaussian(self.relation(tokens).mean(1)).float()

    def loss(self, prediction, target):
        levels = torch.arange(1, self.n_bins + 1, device=target.device, dtype=target.dtype)
        mean, logvar = self.parameters_of_distribution(prediction)
        return HARNHead.gaussian_nll(mean, logvar, target @ levels)

    @staticmethod
    def parameters_of_distribution(prediction):
        return prediction[:, :1], prediction[:, 1:].clamp(-10, 10)

    def probabilities(self, prediction):
        mean, logvar = self.parameters_of_distribution(prediction)
        thresholds = torch.arange(1.5, self.n_bins, device=mean.device)
        cdf = torch.special.ndtr((thresholds - mean) * torch.exp(-0.5 * logvar))
        return torch.cat((torch.zeros_like(mean), cdf, torch.ones_like(mean)), dim=1).diff(dim=1)


def ensure_timm():
    try:
        import timm
        from packaging.version import Version
    except ImportError as exc:
        raise RuntimeError("请先安装：python -m pip install -U 'timm>=1.0.30' huggingface_hub safetensors") from exc
    if Version(timm.__version__) < Version("1.0.30"):
        raise RuntimeError(f"当前 timm={timm.__version__}，需要 >=1.0.30：python -m pip install -U timm")
    return timm
class PaperVisionBaseline(nn.Module):
    def __init__(self, method, pretrained=True, freeze_backbone=True, dropout=0.35, input_size=None, task_method=None):
        super().__init__()
        requested_key = method.upper().replace("-", "").replace("_", "")
        task_key = None if task_method is None else task_method.upper().replace("-", "").replace("_", "")
        if task_key == 'ORDINALLDL':
            task_key = 'OLDL'
        if requested_key == 'ORDINALLDL':
            requested_key = 'OLDL'
        task_key=TASK_BASELINE_ALIASES.get(task_key,task_key)
        requested_key=TASK_BASELINE_ALIASES.get(requested_key,requested_key)
        if requested_key in TASK_BASELINE_METHODS and task_key is None:
            task_key = requested_key
            requested_key = TASK_BASELINE_BACKBONE
        key = requested_key
        if key not in PAPERS:
            raise ValueError(f"未知方法 {method}，可选：{METHODS}")
        timm = ensure_timm()
        if task_key is not None and task_key not in TASK_BASELINE_METHODS:
            raise ValueError(f"unknown task head {task_method}, choices are {TASK_BASELINE_METHODS}")
        self.method = task_key or key
        self.backbone_method = key
        self.task_method = task_key
        self.pretrained = bool(pretrained)
        self.freeze_backbone = bool(freeze_backbone)
        cfg = PAPERS[key]
        model_kwargs = {"num_classes": 0}
        if "pool" in cfg:
            model_kwargs["global_pool"] = cfg["pool"]
        try:
            self.backbone = timm.create_model(cfg["model"], pretrained=pretrained, **model_kwargs)
        except Exception as exc:
            raise RuntimeError(f"{key} 官方架构或预训练权重加载失败：{cfg['model']}。检查 timm 版本、网络访问及 Hugging Face 缓存。不会自动回退到随机权重。") from exc
        data_cfg = timm.data.resolve_model_data_config(self.backbone)
        self.input_size = int(input_size or cfg["size"])
        self.interpolation = "bicubic" if "bicubic" in str(data_cfg.get("interpolation", "bicubic")).lower() else "bilinear"
        self.register_buffer("mean", torch.tensor(data_cfg.get("mean", (0.485, 0.456, 0.406)), dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(data_cfg.get("std", (0.229, 0.224, 0.225)), dtype=torch.float32).view(1, 3, 1, 1))
        dim = getattr(self.backbone, "num_features", None)
        if not isinstance(dim, int) or dim < 1:
            raise RuntimeError(f"{key} 骨干没有有效 num_features，无法安全添加预测头")
        self.feature_dim=int(dim)
        if task_key == 'CORAL':
            self.head=nn.Sequential(nn.Dropout(float(dropout)),CoralLayer(dim,num_classes=10,preinit_bias=True))
        else:
            self.head=nn.Sequential(nn.Dropout(float(dropout)),nn.Linear(dim,10))
        self.set_frozen(freeze_backbone)
    def set_frozen(self, freeze=True):
        self.freeze_backbone = bool(freeze)
        for param in self.backbone.parameters():
            param.requires_grad_(not freeze)
        if freeze:
            self.backbone.eval()
        return self
    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self
    def preprocess(self, x):
        if not isinstance(x, torch.Tensor) or x.ndim != 4 or x.shape[1] not in (3, 4):
            raise ValueError("x 必须为 [B,3/4,H,W] 的张量，范围 [0,1]")
        image = x[:, :3].float()
        if image.shape[-2:] != (self.input_size, self.input_size):
            image = F.interpolate(image, size=(self.input_size, self.input_size), mode=self.interpolation, align_corners=False, antialias=True)
        return (image - self.mean) / self.std
    def extract_features(self, x):
        pixels = self.preprocess(x)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.freeze_backbone):
            features = self.backbone(pixels)
        if isinstance(features, (tuple, list)):
            raise RuntimeError(f"{self.method} 返回多路特征，不能未经验证地取其一作为原模型特征")
        if not isinstance(features, torch.Tensor) or features.ndim != 2 or features.shape[1] != self.feature_dim:
            raise RuntimeError(f"{self.method} 特征形状异常：{getattr(features, 'shape', type(features))}")
        return features
    def ordinal_logits_from_features(self, features):
        if self.task_method != 'CORAL':
            raise RuntimeError('ordinal_logits_from_features only applies to CORAL')
        return self.head(features).float()
    def _task_log_probs(self, features):
        logits = self.head(features).float()
        if self.task_method != 'CORAL':
            return F.log_softmax(logits, dim=1)
        exceedance = torch.sigmoid(logits)
        exceedance = torch.cummin(exceedance, dim=1).values
        probs = torch.cat((1.0 - exceedance[:, :1], exceedance[:, :-1] - exceedance[:, 1:], exceedance[:, -1:]), dim=1)
        probs = probs.clamp_min(1e-8)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return probs.log()
    def forward_from_features(self, features, return_pair=False):
        out1 = self._task_log_probs(features)
        if return_pair:
            out2 = self._task_log_probs(features)
            return out1, out2
        return out1
    def forward(self, x, return_pair=False):
        return self.forward_from_features(self.extract_features(x), return_pair=return_pair)
    @torch.no_grad()
    def predict_proba(self, x):
        self.eval()
        return self.forward(x).exp()
def create_baseline(method, pretrained=True, freeze_backbone=True, dropout=0.35, input_size=None):
    key = method.upper().replace("-", "").replace("_", "")
    if key == 'ORDINALLDL':
        key = 'OLDL'
    key=TASK_BASELINE_ALIASES.get(key,key)
    if key in TASK_BASELINE_METHODS:
        return PaperVisionBaseline(TASK_BASELINE_BACKBONE, pretrained=pretrained, freeze_backbone=freeze_backbone, dropout=dropout, input_size=input_size, task_method=key)
    return PaperVisionBaseline(method, pretrained=pretrained, freeze_backbone=freeze_backbone, dropout=dropout, input_size=input_size)
class DistributionLoss(nn.Module):
    def __init__(self,prior=None,alpha=0.5,dm_weight=0.5,emd_weight=1.0,mean_weight=1.0,rank_weight=0.1,rank_temperature=0.5,rdrop_weight=0.0,ce_weight=0.75,nll_weight=None,count_weight_power=0.5,count_weight_max=2.5,tail_weight=0.35,tail_margin=0.02,target_smoothing=2.5,entropy_weight=0.05,dm_per_rating=True,spread_weight=0.0,field_smooth_weight=0.0,rank_count_aware=False,rank_weight_power=None):
        super().__init__()
        if prior is None:
            prior=torch.full((10,),0.1,dtype=torch.float32)
        prior=torch.as_tensor(prior,dtype=torch.float32)
        if prior.ndim!=1 or prior.numel()<3 or not torch.isfinite(prior).all() or (prior<0).any() or prior.sum()<=0:
            raise ValueError("prior必须是至少包含三档的非负有限概率向量")
        self.alpha=float(alpha)
        self.dm_weight=float(dm_weight if nll_weight is None else nll_weight)
        self.emd_weight=float(emd_weight)
        self.mean_weight=float(mean_weight)
        self.rank_weight=float(rank_weight)
        self.rank_temperature=float(rank_temperature)
        self.rdrop_weight=float(rdrop_weight)
        self.ce_weight=float(ce_weight)
        self.count_weight_power=float(count_weight_power)
        self.count_weight_max=float(count_weight_max)
        self.tail_weight=float(tail_weight)
        self.tail_margin=float(tail_margin)
        self.target_smoothing=float(target_smoothing)
        self.entropy_weight=float(entropy_weight)
        self.spread_weight=float(spread_weight)
        self.field_smooth_weight=float(field_smooth_weight)
        self.rank_count_aware=bool(rank_count_aware)
        self.rank_weight_power=self.count_weight_power if rank_weight_power is None else float(rank_weight_power)
        self.dm_per_rating=bool(dm_per_rating)
        if self.count_weight_power<0:
            raise ValueError("count_weight_power必须非负")
        if self.rank_weight_power<0:
            raise ValueError("rank_weight_power必须非负")
        if self.count_weight_max<1:
            raise ValueError("count_weight_max必须至少为1")
        if self.target_smoothing<0:
            raise ValueError("target_smoothing必须非负")
        if self.entropy_weight<0:
            raise ValueError("entropy_weight必须非负")
        if self.spread_weight<0:
            raise ValueError("spread_weight必须非负")
        if self.field_smooth_weight<0:
            raise ValueError("field_smooth_weight必须非负")
        self.register_buffer("prior",prior/prior.sum())
        # Keep the mean and ranking penalties in their original 1-to-10 units.
        self.register_buffer("bins",torch.linspace(1,10,prior.numel(),dtype=torch.float32).unsqueeze(0))
        self.tail_start=math.ceil((7.5-1.0)*(prior.numel()-1)/9.0)
        self.log_bin_count=math.log(prior.numel())
    def _rank(self,pred_mean,true_mean,counts,reliability=None):
        valid = counts.float() >= 2 if self.rank_count_aware else torch.ones_like(counts, dtype=torch.bool)
        if int(valid.sum())<2:
            return pred_mean.sum()*0.0
        target_diff=true_mean[:,None]-true_mean[None,:]
        pair=valid[:,None]&valid[None,:]&(target_diff.abs()>=0.35)
        pair=torch.triu(pair,diagonal=1)
        if not bool(pair.any()):
            return pred_mean.sum()*0.0
        pred_diff=pred_mean[:,None]-pred_mean[None,:]
        labels=(target_diff[pair]>0).float()
        pair_loss=F.binary_cross_entropy_with_logits(pred_diff[pair]/self.rank_temperature,labels,reduction='none')
        if reliability is None:
            return pair_loss.mean()
        pair_reliability=((reliability[:,None]+reliability[None,:])*0.5)[pair]
        return (pair_loss*pair_reliability).sum()/pair_reliability.sum().clamp_min(1e-8)
    def _one(self,logp,target,counts,concentration):
        alpha=concentration.float().clamp_min(1e-6)
        counts=counts.float().clamp_min(1.0)
        target=target.float().clamp_min(0.0)
        target=target/target.sum(dim=1,keepdim=True).clamp_min(1e-8)
        observed_target=target
        observed_mean=(observed_target*self.bins).sum(dim=1)
        count_vector=observed_target*counts[:,None]
        total_alpha=alpha.sum(dim=1)
        dm_nll=-(torch.lgamma(total_alpha)-torch.lgamma(total_alpha+counts)+torch.lgamma(alpha+count_vector).sum(dim=1)-torch.lgamma(alpha).sum(dim=1))
        if self.dm_per_rating:
            dm_nll=dm_nll/counts.clamp_min(1.0)
        probs=logp.float().exp().clamp_min(1e-8)
        probs=probs/probs.sum(dim=1,keepdim=True).clamp_min(1e-8)
        prior_batch=self.prior.to(device=target.device,dtype=target.dtype).unsqueeze(0)
        calibration_target=observed_target
        if self.target_smoothing>0:
            calibration_target=(observed_target*counts[:,None]+self.target_smoothing*prior_batch)/(counts[:,None]+self.target_smoothing)
            calibration_target=calibration_target/calibration_target.sum(dim=1,keepdim=True).clamp_min(1e-8)
        cdf_diff=probs.cumsum(dim=1)-observed_target.cumsum(dim=1)
        emd=cdf_diff.square().mean(dim=1).clamp_min(1e-8).sqrt()
        pred_mean=(probs*self.bins).sum(dim=1)
        true_mean=(observed_target*self.bins).sum(dim=1)
        mean_loss=F.smooth_l1_loss(pred_mean,true_mean,beta=1.0,reduction='none')/9.0
        cross_entropy=-(calibration_target*logp.float()).sum(dim=1)
        target_tail=observed_target[:,self.tail_start:].sum(dim=1)
        predicted_tail=probs[:,self.tail_start:].sum(dim=1)
        tail_relevance=torch.sigmoid((observed_mean-6.75)/0.65)*(counts/(counts+1.0)).sqrt()
        tail_confidence=(counts/(counts+self.target_smoothing).clamp_min(1e-8)).sqrt()
        tail_loss=F.relu(target_tail-predicted_tail-self.tail_margin).square()*tail_relevance*tail_confidence
        predicted_entropy=-(probs*probs.clamp_min(1e-8).log()).sum(dim=1)
        target_entropy=-(calibration_target*calibration_target.clamp_min(1e-8).log()).sum(dim=1)
        entropy_loss=((predicted_entropy-target_entropy.detach())/self.log_bin_count).square()*tail_confidence
        reliability=counts.pow(self.count_weight_power).clamp(0.8,self.count_weight_max)
        rank_reliability=counts.pow(self.rank_weight_power).clamp(0.8,self.count_weight_max) if self.rank_count_aware else None
        rank=self._rank(pred_mean,observed_mean,counts,rank_reliability)
        reliable_mask=counts>=2.0
        if int(reliable_mask.sum())>3:
            reliable_mean=observed_mean[reliable_mask]
            reliable_target=observed_target[reliable_mask]
            reliable_counts=counts[reliable_mask]
            observed_variance=(reliable_target*(self.bins-reliable_mean[:,None]).square()).sum(dim=1)
            signal_variance=((reliable_mean-reliable_mean.mean()).square()-observed_variance/reliable_counts.clamp_min(1.0)).clamp_min(0.0).mean().detach()
            predicted_variance=(pred_mean[reliable_mask]-pred_mean[reliable_mask].mean()).square().mean()
            spread_loss=((predicted_variance-signal_variance)/2.0).square()
        else:
            spread_loss=pred_mean.sum()*0.0
        log_centered=logp.float()-logp.float().mean(dim=1,keepdim=True)
        force=-log_centered[:,1:]+log_centered[:,:-1]
        force_curvature=force[:,1:]-force[:,:-1]
        field_smooth=force_curvature.square().mean(dim=1)
        point=self.dm_weight*dm_nll+self.ce_weight*cross_entropy+self.emd_weight*emd+self.mean_weight*mean_loss+self.tail_weight*tail_loss+self.entropy_weight*entropy_loss+self.spread_weight*spread_loss+self.field_smooth_weight*field_smooth
        weighted_point=(point*reliability).sum()/reliability.sum().clamp_min(1e-8)
        return weighted_point + self.rank_weight * rank,probs
    def forward(self,output,target,counts=None,concentration=None):
        outputs=output if isinstance(output,(tuple,list)) else (output,)
        concentrations=concentration if isinstance(concentration,(tuple,list)) else (concentration,)
        if len(outputs) not in (1,2):
            raise ValueError("输出必须是一个或两个评分分布张量")
        if concentration is None:
            raise ValueError("ECDT训练必须传入模型返回的Dirichlet浓度参数")
        if len(concentrations)!=len(outputs):
            raise ValueError("输出与Dirichlet浓度数量不一致")
        target=target.to(device=outputs[0].device,dtype=torch.float32)
        if counts is None:
            counts=torch.ones(target.shape[0],device=outputs[0].device,dtype=torch.float32)
        counts=counts.to(device=outputs[0].device,dtype=torch.float32)
        loss_a,prob_a=self._one(outputs[0],target,counts,concentrations[0])
        if len(outputs)==1:
            return loss_a
        loss_b,prob_b=self._one(outputs[1],target,counts,concentrations[1])
        log_a=prob_a.clamp_min(1e-8).log()
        log_b=prob_b.clamp_min(1e-8).log()
        kl_ab=(prob_a*(log_a-log_b)).sum(dim=1).mean()
        kl_ba=(prob_b*(log_b-log_a)).sum(dim=1).mean()
        return 0.5*(loss_a+loss_b)+0.5*self.rdrop_weight*(kl_ab+kl_ba)
