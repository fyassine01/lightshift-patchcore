"""PatchCore, re-implemented to follow the authors' reference code.

Reference: amazon-science/patchcore-inspection, commit
fcaa92f124fb1ad74a7acf56726decd4b27cbcad (Apache-2.0), files
src/patchcore/{patchcore,common,sampler}.py, bin/run_patchcore.py and
src/patchcore/datasets/mvtec.py. Roth et al., "Towards Total Recall in
Industrial Anomaly Detection", CVPR 2022.

What is reproduced, step by step (reference function in brackets):

1. Image: Resize(256), CenterCrop(224), ToTensor, ImageNet normalisation
   [MVTecDataset.transform_img].
2. Backbone: torchvision wide_resnet50_2, ImageNet weights IMAGENET1K_V1
   (= pretrained=True), features at the output of layer2 and layer3; the
   forward pass stops after the last requested layer
   [NetworkFeatureAggregator].
3. Local patches: Unfold(kernel 3, stride 1, padding 1) on each layer
   [PatchMaker.patchify].
4. The layer3 patch grid is resized bilinearly (align_corners=False) to the
   layer2 grid [PatchCore._embed].
5. Each layer: flatten C x 3 x 3 and adaptive_avg_pool1d to 1024
   [MeanMapper]; stack layers, flatten, adaptive_avg_pool1d to 1024
   [Aggregator].
6. Memory bank: approximate greedy coreset, 10 random starting points,
   random projection to 128 dimensions without bias, Euclidean distances
   [ApproximateGreedyCoresetSampler].
7. Patch score: squared L2 distance to the nearest bank feature, averaged
   over k neighbours, k = 1 [NearestNeighbourScorer with faiss.IndexFlatL2].
   The CLI flag --anomaly_scorer_num_nn is passed to PatchCore.load under a
   different name (anomaly_score_num_nn) and is ignored, so every reference
   run uses k = 1.
8. Image score: maximum patch score [PatchMaker.score]. The reweighting of
   the paper's Eq. 7 is not in the reference code and is not used here.
9. Segmentation: bilinear resize of the patch-score grid to 224 x 224, then
   a Gaussian filter with sigma 4 [RescaleSegmentor].

Random numbers: the reference seeds Python, NumPy and torch globally
(utils.fix_seeds) and then draws the coreset starting points with
np.random.choice and the projection with the default init of
torch.nn.Linear. This module does the same, with the global generators, so
that given the same seed and the same inputs it picks the same coreset.

Nearest neighbours are computed with torch instead of faiss. Both give
exact squared L2 distances in float32; they can differ in the last bits.
experiments/check_patchcore_reference.py measures the difference against
the reference code.
"""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from torchvision import models, transforms

REFERENCE_REPOSITORY = "https://github.com/amazon-science/patchcore-inspection"
REFERENCE_COMMIT = "fcaa92f124fb1ad74a7acf56726decd4b27cbcad"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
WEIGHTS_URL = "https://download.pytorch.org/models/wide_resnet50_2-95faca4d.pth"
WEIGHTS_SHA256 = "95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8"
WEIGHTS_BYTES = 138_223_492


@dataclass(frozen=True)
class PatchCoreConfig:
    """Settings of the reference WRN50 run (README, IM224_WR50_L2-3)."""

    layers: tuple = ("layer2", "layer3")
    resize: int = 256
    imagesize: int = 224
    patchsize: int = 3
    patchstride: int = 1
    pretrain_embed_dimension: int = 1024
    target_embed_dimension: int = 1024
    coreset_percentage: float = 0.01
    coreset_starting_points: int = 10
    coreset_projection_dimension: int = 128
    num_nn: int = 1
    smoothing_sigma: float = 4.0
    seed: int = 0
    weights: str = "IMAGENET1K_V1"

    def to_dict(self):
        out = asdict(self)
        out["layers"] = list(self.layers)
        return out


def fix_seeds(seed):
    """Seed Python, NumPy and torch, as utils.fix_seeds does in the reference."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def image_transform(config=PatchCoreConfig()):
    return transforms.Compose([
        transforms.Resize(config.resize),
        transforms.CenterCrop(config.imagesize),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def mask_transform(config=PatchCoreConfig()):
    return transforms.Compose([
        transforms.Resize(config.resize),
        transforms.CenterCrop(config.imagesize),
        transforms.ToTensor(),
    ])


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def weights_path():
    return Path(torch.hub.get_dir()) / "checkpoints" / Path(WEIGHTS_URL).name


def verify_weights(path=None):
    """Return the cached weights file after checking its full SHA-256."""
    path = Path(path) if path else weights_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; download {WEIGHTS_URL}")
    digest = file_sha256(path)
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"{path}: SHA-256 {digest} != {WEIGHTS_SHA256}")
    return path


def load_backbone(config=PatchCoreConfig(), pretrained=True):
    """wide_resnet50_2 in eval mode. pretrained=False gives random weights (tests)."""
    if pretrained:
        if config.weights != "IMAGENET1K_V1":
            raise ValueError("the reference uses IMAGENET1K_V1 (pretrained=True)")
        verify_weights()
        backbone = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1)
    else:
        backbone = models.wide_resnet50_2(weights=None)
    return backbone.eval()


class FeatureExtractor(torch.nn.Module):
    """Runs a torchvision ResNet only up to the last requested layer."""

    STAGES = ("layer1", "layer2", "layer3", "layer4")

    def __init__(self, backbone, layers):
        super().__init__()
        unknown = [x for x in layers if x not in self.STAGES]
        if unknown:
            raise ValueError(f"unsupported layers {unknown}")
        self.backbone = backbone
        self.layers = tuple(layers)
        self.last = max(self.STAGES.index(x) for x in layers)

    @torch.no_grad()
    def forward(self, images):
        b = self.backbone
        x = b.maxpool(b.relu(b.bn1(b.conv1(images))))
        out = {}
        for stage in self.STAGES[: self.last + 1]:
            x = getattr(b, stage)(x)
            if stage in self.layers:
                out[stage] = x
        return out


def patchify(features, patchsize=3, stride=1):
    """[B, C, H, W] -> ([B, h*w, C, p, p], (h, w)), as PatchMaker.patchify."""
    padding = int((patchsize - 1) / 2)
    unfolder = torch.nn.Unfold(kernel_size=patchsize, stride=stride, padding=padding, dilation=1)
    unfolded = unfolder(features)
    grid = [int((s + 2 * padding - 1 * (patchsize - 1) - 1) / stride + 1) for s in features.shape[-2:]]
    unfolded = unfolded.reshape(*features.shape[:2], patchsize, patchsize, -1)
    return unfolded.permute(0, 4, 1, 2, 3), grid


def _align_grid(patches, grid, reference_grid):
    """Resize a [B, h*w, C, p, p] patch tensor to the reference grid (PatchCore._embed)."""
    x = patches.reshape(patches.shape[0], grid[0], grid[1], *patches.shape[2:])
    x = x.permute(0, -3, -2, -1, 1, 2)
    base = x.shape
    x = x.reshape(-1, *x.shape[-2:])
    x = F.interpolate(x.unsqueeze(1), size=tuple(reference_grid), mode="bilinear", align_corners=False)
    x = x.squeeze(1).reshape(*base[:-2], reference_grid[0], reference_grid[1])
    x = x.permute(0, -2, -1, 1, 2, 3)
    return x.reshape(len(x), -1, *x.shape[-3:])


def embed_feature_maps(feature_maps, config=PatchCoreConfig()):
    """Layer feature maps (in config.layers order) -> ([B*h*w, D], (h, w))."""
    patched = [patchify(x, config.patchsize, config.patchstride) for x in feature_maps]
    grids = [g for _, g in patched]
    patches = [p for p, _ in patched]
    for i in range(1, len(patches)):
        patches[i] = _align_grid(patches[i], grids[i], grids[0])
    patches = [x.reshape(-1, *x.shape[-3:]) for x in patches]
    mapped = [
        F.adaptive_avg_pool1d(x.reshape(len(x), 1, -1), config.pretrain_embed_dimension).squeeze(1)
        for x in patches
    ]
    stacked = torch.stack(mapped, dim=1)
    stacked = stacked.reshape(len(stacked), 1, -1)
    pooled = F.adaptive_avg_pool1d(stacked, config.target_embed_dimension)
    return pooled.reshape(len(pooled), -1), tuple(grids[0])


def _pairwise_euclidean(a, b):
    """Same arithmetic as GreedyCoresetSampler._compute_batchwise_differences."""
    a_a = a.unsqueeze(1).bmm(a.unsqueeze(2)).reshape(-1, 1)
    b_b = b.unsqueeze(1).bmm(b.unsqueeze(2)).reshape(1, -1)
    a_b = a.mm(b.T)
    return (-2 * a_b + a_a + b_b).clamp(0, None).sqrt()


def project_features(features, dimension=128):
    """Random projection with torch.nn.Linear default init (global torch RNG)."""
    if features.shape[1] == dimension:
        return features
    mapper = torch.nn.Linear(features.shape[1], dimension, bias=False)
    with torch.no_grad():
        return mapper(features)


def approximate_greedy_coreset(features, percentage, starting_points=10, projection_dimension=128):
    """Indices chosen by ApproximateGreedyCoresetSampler, with the global RNGs.

    features: float tensor [N, D]. Returns an int64 numpy array of
    int(N * percentage) indices, in selection order.
    """
    if not 0 < percentage < 1:
        raise ValueError("percentage must be in (0, 1)")
    features = torch.as_tensor(features)
    reduced = project_features(features, projection_dimension)
    n_start = int(np.clip(starting_points, None, len(reduced)))
    start = np.random.choice(len(reduced), n_start, replace=False).tolist()
    with torch.no_grad():
        anchor = torch.mean(_pairwise_euclidean(reduced, reduced[start]), axis=-1).reshape(-1, 1)
        chosen = []
        for _ in range(int(len(reduced) * percentage)):
            index = torch.argmax(anchor).item()
            chosen.append(index)
            distance = _pairwise_euclidean(reduced, reduced[index:index + 1])
            anchor = torch.min(torch.cat([anchor, distance], dim=-1), dim=1).values.reshape(-1, 1)
    return np.array(chosen, dtype=np.int64)


def squared_l2_nearest(queries, bank, k=1, chunk=4096):
    """Squared L2 distances to the k nearest bank rows, as IndexFlatL2.search.

    Returns (distances [Q, k], indices [Q, k]) sorted by distance.
    """
    queries = torch.as_tensor(queries, dtype=torch.float32)
    bank = torch.as_tensor(bank, dtype=torch.float32)
    if k > len(bank):
        raise ValueError("k larger than the memory bank")
    bank_sq = (bank * bank).sum(1)
    out_d, out_i = [], []
    for start in range(0, len(queries), chunk):
        q = queries[start:start + chunk]
        d = (q * q).sum(1, keepdim=True) - 2 * q @ bank.T + bank_sq
        d = d.clamp_min(0)
        values, indices = torch.topk(d, k, dim=1, largest=False, sorted=True)
        out_d.append(values)
        out_i.append(indices)
    return torch.cat(out_d).numpy(), torch.cat(out_i).numpy()


def segmentation_maps(patch_scores, imagesize=224, sigma=4.0):
    """[B, h, w] patch scores -> list of [imagesize, imagesize] maps (RescaleSegmentor)."""
    scores = torch.as_tensor(np.asarray(patch_scores), dtype=torch.float32).unsqueeze(1)
    scores = F.interpolate(scores, size=imagesize, mode="bilinear", align_corners=False)
    return [ndimage.gaussian_filter(s, sigma=sigma) for s in scores.squeeze(1).numpy()]


@dataclass
class FitReport:
    images: int = 0
    patches: int = 0
    bank_size: int = 0
    grid: tuple = ()
    embed_seconds: float = 0.0
    coreset_seconds: float = 0.0
    extra: dict = field(default_factory=dict)


class PatchCore:
    """Memory-bank detector. Feed it normalised [B, 3, 224, 224] tensors."""

    def __init__(self, config=PatchCoreConfig(), backbone=None, device="cpu", pretrained=True):
        self.config = config
        self.device = torch.device(device)
        backbone = backbone if backbone is not None else load_backbone(config, pretrained)
        self.extractor = FeatureExtractor(backbone.to(self.device).eval(), config.layers)
        self.bank = None
        self.coreset_indices = None
        self.report = FitReport()

    @torch.no_grad()
    def embed(self, images):
        images = images.to(torch.float).to(self.device)
        maps = self.extractor(images)
        features, grid = embed_feature_maps([maps[x] for x in self.config.layers], self.config)
        return features.cpu(), grid

    def fit(self, batches):
        """Build the memory bank from an iterable of image batches."""
        start = time.perf_counter()
        features, n_images, grid = [], 0, None
        for images in batches:
            f, grid = self.embed(images)
            features.append(f)
            n_images += len(images)
        features = torch.cat(features)
        embed_done = time.perf_counter()
        if self.config.coreset_percentage >= 1:
            self.coreset_indices = np.arange(len(features))
        else:
            self.coreset_indices = approximate_greedy_coreset(
                features,
                self.config.coreset_percentage,
                self.config.coreset_starting_points,
                self.config.coreset_projection_dimension,
            )
        self.bank = features[self.coreset_indices].contiguous()
        self.report = FitReport(
            images=n_images, patches=len(features), bank_size=len(self.bank), grid=grid,
            embed_seconds=embed_done - start, coreset_seconds=time.perf_counter() - embed_done,
        )
        return self.report

    def predict(self, images, with_maps=True):
        """Return (image_scores [B], patch_scores [B, h, w], maps or None)."""
        if self.bank is None:
            raise RuntimeError("fit() first")
        features, grid = self.embed(images)
        distances, _ = squared_l2_nearest(features, self.bank, self.config.num_nn)
        patch = distances.mean(axis=-1).reshape(len(images), grid[0], grid[1])
        image_scores = patch.reshape(len(images), -1).max(axis=-1)
        maps = segmentation_maps(patch, self.config.imagesize, self.config.smoothing_sigma) if with_maps else None
        return image_scores, patch, maps
