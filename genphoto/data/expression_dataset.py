"""Expression-conditioned dataset for adapting Generative Photography to facial expression control.

Mirrors the structure of the original camera-conditioned datasets (e.g. ``CameraShutterSpeed``):
each training sample is a sequence of ``sample_n_frames`` frames showing the same identity at
different expression intensities, plus a 6-channel ``camera_embedding`` consisting of:

    - 3 channels of *physical* intensity signal (scalar broadcast to spatial map), and
    - 3 channels of *Contrastive Camera Learning (CCL)* signal (CLIP text-embedding differences
      between consecutive intensity prompts).

The 6-channel layout keeps the encoder configuration ``cin: 384`` (= 6 * downscale_factor**2)
unchanged so the rest of the architecture is reused as-is.

Multi-AU conditioning (E1, 2026-11-19): with three label keys (e.g. smile, brow raise, brow
lower) each physical channel carries one key's value and each CCL channel is built from that
key's own prompt (``<smile intensity: …>``, ``<brow raise intensity: …>``, …), so the layout
and ``cin: 384`` stay the same. With one key everything is broadcast as before.
"""

import json
import math
import os
import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from einops import rearrange
from torch.utils.data.dataset import Dataset
from transformers import CLIPTextModel, CLIPTokenizer


def create_intensity_embedding(
    intensity_values: torch.Tensor,
    target_height: int,
    target_width: int,
    num_channels: int = 3,
) -> torch.Tensor:
    """Broadcast a scalar expression intensity per frame into a ``[f, num_channels, H, W]`` map.

    Direct analog of ``create_shutter_speed_embedding`` from the camera codebase: encode the
    parameter as a constant spatial channel per frame so the encoder receives a value that is
    spatially uniform but temporally varying.

    Args:
        intensity_values: ``[f, 1]`` tensor of scalar intensities (typically AU12 in ``[0, 1]``),
            broadcast to every channel; or ``[f, num_channels]``, one value per channel (multi-AU).
        target_height: spatial height ``H`` for the output map.
        target_width: spatial width ``W`` for the output map.
        num_channels: number of physical channels to emit (kept at 3 to keep the encoder's
            6-channel input layout).

    Returns:
        Tensor of shape ``[f, num_channels, H, W]`` with the intensity broadcast across space.
    """
    f = intensity_values.shape[0]
    k = intensity_values.numel() // f
    if k not in (1, num_channels):
        raise ValueError(f"Expected 1 or {num_channels} values per frame, got {k}.")
    scales = intensity_values.reshape(f, k, 1, 1).expand(f, num_channels, target_height, target_width)
    return scales.contiguous().float()


def build_ccl_embedding(
    intensity_values: torch.Tensor,
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    target_height: int,
    target_width: int,
    prompt_template: str = "<smile intensity: {value:.3f}>",
    pad_dim: int = 128,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """Build the CCL (Contrastive Camera Learning) channel from per-frame intensity prompts.

    For each frame ``i`` we form a prompt encoding the intensity value, encode it with CLIP, and
    take the difference to the previous frame's hidden state. The trailing entry uses the
    last-minus-first difference (matches the original implementation). The resulting per-frame
    difference tensor of shape ``[f, 77, 768]`` is right-padded to ``[f, 128, 768]`` and reshaped
    to ``[f, H, W]`` (H=256, W=384 by default → 128*768 = 256*384).

    Returns a ``[f, 3, H, W]`` tensor (channel-broadcast).
    """
    f = intensity_values.shape[0]
    prompts = [prompt_template.format(value=v.item()) for v in intensity_values]

    with torch.no_grad():
        prompt_ids = tokenizer(
            prompts,
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        encoder_hidden_states = text_encoder(input_ids=prompt_ids).last_hidden_state  # [f, 77, 768]

    differences: List[torch.Tensor] = []
    for i in range(1, encoder_hidden_states.size(0)):
        differences.append((encoder_hidden_states[i] - encoder_hidden_states[i - 1]).unsqueeze(0))
    differences.append((encoder_hidden_states[-1] - encoder_hidden_states[0]).unsqueeze(0))
    diffs = torch.cat(differences, dim=0)  # [f, 77, 768]

    pad_length = pad_dim - diffs.size(1)
    if pad_length > 0:
        diffs = F.pad(diffs, (0, 0, 0, pad_length))  # pad sequence dim to 128
    elif pad_length < 0:
        diffs = diffs[:, :pad_dim, :]

    expected = target_height * target_width
    actual = diffs.size(1) * diffs.size(2)
    if actual != expected:
        raise ValueError(
            f"CCL flat size {actual} (= {diffs.size(1)} * {diffs.size(2)}) does not match "
            f"target H*W = {target_height} * {target_width} = {expected}. Adjust pad_dim or "
            "sample_size so they multiply consistently."
        )

    ccl = diffs.reshape(f, target_height, target_width).unsqueeze(1)  # [f, 1, H, W]
    ccl = ccl.expand(-1, 3, -1, -1).contiguous()  # [f, 3, H, W]
    return ccl


def build_conditioning(
    intensity_values: torch.Tensor,
    tokenizer: CLIPTokenizer,
    text_encoder: CLIPTextModel,
    target_height: int,
    target_width: int,
    prompt_templates: Sequence[str],
    device: torch.device = torch.device("cpu"),
    layout: str = "broadcast",
) -> torch.Tensor:
    """The ``[f, 6, H, W]`` expression embedding: 3 physical + 3 CCL channels.

    One template: ``intensity_values`` is ``[f, 1]`` and both halves are broadcast, exactly the
    single-axis embedding. Three templates: ``intensity_values`` is ``[f, 3]``; physical channel
    ``k`` carries value ``k`` and CCL channel ``k`` is the CCL map of template ``k``'s prompts.

    ``layout="thin"`` (one template only; the C-thin arm, 2026-11-27) gives the single key the
    input share one key has in the 3-key layout: physical channel 0 and CCL channel 0 carry it,
    and the other four channels are zero.
    """
    templates = list(prompt_templates)
    k = len(templates)
    if k not in (1, 3) or intensity_values.dim() != 2 or intensity_values.shape[1] != k:
        raise ValueError(f"Need 1 or 3 prompt templates matching intensity_values [f, k]; got "
                         f"{k} templates and shape {tuple(intensity_values.shape)}.")
    if layout not in ("broadcast", "thin") or (layout == "thin" and k != 1):
        raise ValueError(f"layout must be 'broadcast', or 'thin' with one template; got {layout!r} with {k}.")
    physical = create_intensity_embedding(intensity_values, target_height, target_width)
    ccl = torch.cat([
        build_ccl_embedding(intensity_values[:, j:j + 1], tokenizer, text_encoder, target_height,
                            target_width, prompt_template=t, device=device)[:, :1]
        for j, t in enumerate(templates)
    ], dim=1)
    if layout == "thin":
        physical = torch.cat((physical[:, :1], torch.zeros_like(physical[:, 1:])), dim=1)
        ccl = torch.cat((ccl, torch.zeros_like(ccl).expand(-1, 2, -1, -1)), dim=1)
    elif k == 1:
        ccl = ccl.expand(-1, 3, -1, -1).contiguous()
    return torch.cat((physical.to(ccl.device), ccl), dim=1)


def _select_intensity_progression(
    frame_intensities: Sequence[float],
    sample_n_frames: int,
) -> List[int]:
    """Pick ``sample_n_frames`` frame indices forming a monotonically increasing intensity ramp.

    Strategy: sort all frames by their intensity (ascending) and then take ``sample_n_frames``
    indices spaced evenly through the sorted list. This yields a clean low → high progression
    while still drawing from a single source clip (so identity / lighting / pose stay consistent).
    """
    if len(frame_intensities) < sample_n_frames:
        raise ValueError(
            f"Clip has only {len(frame_intensities)} frames, need at least {sample_n_frames}."
        )
    order = np.argsort(np.asarray(frame_intensities, dtype=np.float64))
    picks = np.linspace(0, len(order) - 1, sample_n_frames).round().astype(int)
    return [int(order[p]) for p in picks]


SEQUENCE_MODES = ("ramp", "constant", "permuted", "bridge")


def _normalize_mode_probs(mode_probs: Mapping[str, float]) -> Dict[str, float]:
    probs = {str(k): float(v) for k, v in dict(mode_probs).items()}
    unknown = set(probs) - set(SEQUENCE_MODES)
    if unknown:
        raise ValueError(f"Unknown sequence modes {sorted(unknown)}; expected a subset of {SEQUENCE_MODES}.")
    if any(v < 0 for v in probs.values()) or sum(probs.values()) <= 0:
        raise ValueError(f"sequence_mode_probs must be non-negative with a positive sum, got {probs}.")
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items() if v > 0}


def _build_constant_pool(
    clip_frame_intensities: Sequence[Sequence[float]],
    sample_n_frames: int,
    levels: Sequence[float],
    tolerance: float,
) -> List[Tuple[float, List[Tuple[int, List[int]]]]]:
    """For each target level, list every (clip, frames within ``tolerance``) able to fill a clip.

    Levels no clip can support are dropped, so sampling a level uniformly from the pool rebalances
    toward the rare low-AU12 end instead of mirroring MEAD-happy's high-intensity skew.
    """
    pool = []
    for level in levels:
        candidates = []
        for clip_idx, intensities in enumerate(clip_frame_intensities):
            near = [i for i, v in enumerate(intensities) if abs(float(v) - level) <= tolerance]
            if len(near) >= sample_n_frames:
                candidates.append((clip_idx, near))
        if candidates:
            pool.append((float(level), candidates))
    return pool


def _select_constant_frames(
    pool: Sequence[Tuple[float, Sequence[Tuple[int, Sequence[int]]]]],
    sample_n_frames: int,
    rng=random,
) -> Tuple[int, List[int]]:
    """Uniform level → uniform supporting clip → ``sample_n_frames`` of its near-level frames.

    Frames keep their temporal order so the motion prior sees natural video dynamics.
    """
    _, candidates = rng.choice(pool)
    clip_idx, near = rng.choice(candidates)
    return clip_idx, sorted(rng.sample(list(near), sample_n_frames))


def _select_permuted_progression(
    frame_intensities: Sequence[float],
    sample_n_frames: int,
    rng=random,
) -> List[int]:
    """The ramp's frames in a random non-identity order (a non-monotonic intensity trajectory)."""
    ramp = _select_intensity_progression(frame_intensities, sample_n_frames)
    if sample_n_frames < 2:
        return ramp
    perm = list(range(sample_n_frames))
    while perm == sorted(perm):
        rng.shuffle(perm)
    return [ramp[p] for p in perm]


def _build_bridge_pairs(
    clip_actors: Sequence[str],
    clip_emotions: Sequence[str],
    low_emotion: str,
    high_emotion: str,
) -> List[Tuple[List[int], List[int]]]:
    """Per actor with clips of both emotions: (``low_emotion`` clip indices, ``high_emotion`` ones)."""
    by_actor: Dict[str, Tuple[List[int], List[int]]] = {}
    for clip_idx, (actor, emotion) in enumerate(zip(clip_actors, clip_emotions)):
        emotion = emotion.lower()
        if emotion in (low_emotion, high_emotion):
            by_actor.setdefault(actor, ([], []))[emotion == high_emotion].append(clip_idx)
    return [by_actor[a] for a in sorted(by_actor) if all(by_actor[a])]


def _select_bridge_clips(
    pairs: Sequence[Tuple[Sequence[int], Sequence[int]]],
    rng=random,
) -> Tuple[int, int]:
    """Uniform actor → uniform low-emotion clip and uniform high-emotion clip of that actor."""
    low, high = rng.choice(pairs)
    return rng.choice(low), rng.choice(high)


def _select_bridge_progression(
    low_intensities: Sequence[float],
    high_intensities: Sequence[float],
    sample_n_frames: int,
) -> List[Tuple[int, int]]:
    """The ramp selection over the union of two clips' frames, as (0 = low / 1 = high clip, frame).

    With a neutral and a happy clip of the same actor this yields a neutral → full-smile ramp,
    which MEAD-happy clips alone rarely reach at the low end.
    """
    n_low = len(low_intensities)
    picks = _select_intensity_progression(list(low_intensities) + list(high_intensities), sample_n_frames)
    return [(0, i) if i < n_low else (1, i - n_low) for i in picks]


# T-shuf donors: an offset that keeps the donor RNG's stream unrelated to the global `random` stream,
# which DataLoader workers seed with the same torch.initial_seed().
DONOR_SEED_OFFSET = 0x9E3779B97F4A7C15


def frame_value(frame_meta: Mapping, key: str) -> float:
    """A frame's label ``key``; ``au12`` falls back to the legacy ``intensity`` field."""
    if key == "au12":
        return float(frame_meta.get("au12", frame_meta.get("intensity", 0.0)))
    return float(frame_meta[key])


class ExpressionMEAD(Dataset):
    """Same-identity, varying-expression-intensity dataset built from preprocessed MEAD clips.

    The expected ``annotation_json`` is produced by ``scripts/preprocess_mead.py`` and is a list
    of clip records of the form::

        {
            "clip_id": "M003_happy_level_3_001",
            "actor": "M003",
            "emotion": "happy",
            "intensity_level": 3,
            "caption": "A portrait photograph of a man.",
            "frames": [
                {"path": "M003/happy/level_3/001/frame_00000.jpg", "au12": 0.13},
                ...
            ]
        }

    For training, frames within each clip are reordered into a monotonic intensity ramp. For
    validation with an explicit ``intensity_list``, pixel frames still come from a monotonic
    AU12 ramp in the clip (so reference videos are visually distinct), while the scalar targets
    passed to the encoder use ``intensity_list`` (so evaluation uses fixed targets across runs).

    ``sequence_mode_probs`` (training only, e.g. ``{ramp: 0.5, constant: 0.3, permuted: 0.2}``)
    mixes in *constant* sequences (frames within ``constant_level_tolerance`` of a level drawn
    uniformly from ``constant_levels`` evenly spaced levels in [0, 1], from any clip supporting it)
    and *permuted* ramps. Conditioning is always the shown frames' own AU12 labels. ``None``
    keeps the ramp-only behaviour exactly.

    A *bridge* sequence is a ramp over the union of one ``bridge_emotions[0]`` clip and one
    ``bridge_emotions[1]`` clip of the same actor (uniform actor, then uniform clips), e.g. a
    neutral → smile ramp; it needs ``emotion_filter`` to keep both emotions. ``ramp_emotions``
    restricts ramp/permuted sequences to clips of those emotions (a sampled index outside them is
    replaced by a uniform draw from them); constant sequences always draw from every clip.

    Multi-AU (E1). ``label_keys`` lists the frame fields fed to the encoder (default ``["au12"]``),
    with one ``prompt_templates`` entry per key. Sequence *construction* is separate:
    ``ramp_keys`` maps an emotion to the field its clips are ordered by (ramps, permuted ramps,
    bridges toward it, and validation ramps); emotions not listed use ``au12``. Constant sequences
    draw a level per ordering key (uniform key, then uniform level), from every clip. With more
    than one high emotion in ``bridge_emotions`` (``[low, high_1, high_2, ...]``) a bridge first
    draws the high emotion uniformly. Two arms that differ only in ``label_keys`` therefore see the
    same frames. With the defaults every random draw is the single-axis one, so old configs
    reproduce exactly.

    ``clip_level_keys`` (T-clip, 2026-11-28): those label keys are fed as their clip's median on
    every frame instead of the frame's own label. Only the conditioning changes; frame selection
    still uses per-frame values, so the arm sees the same frames as without it. Within a clip their
    CCL channels are then exactly zero, and only a bridge's two clips differ.

    ``clip_level_donor`` (T-shuf, 2026-12-02): ``"own"`` (default) feeds each clip its own levels;
    ``"random"`` feeds each source clip of a sequence the levels of a donor clip drawn uniformly from
    the dataset, anew for every sample, so the clip-level keys keep their distribution but carry no
    information about the shown frames. Donors come from a separate RNG seeded from torch's per-
    process seed, so the global ``random`` stream, and hence frame selection, is unchanged.
    """

    def __init__(
        self,
        root_path: str,
        annotation_json: str,
        clip_model_path: str,
        sample_n_frames: int = 5,
        sample_size: Tuple[int, int] = (256, 384),
        is_Train: bool = True,
        prompt_template: str = "<smile intensity: {value:.3f}>",
        emotion_filter: str = "happy",
        sequence_mode_probs: Optional[Mapping[str, float]] = None,
        constant_levels: int = 11,
        constant_level_tolerance: float = 0.1,
        ramp_emotions: Optional[Sequence[str]] = None,
        bridge_emotions: Sequence[str] = ("neutral", "happy"),
        label_keys: Optional[Sequence[str]] = None,
        prompt_templates: Optional[Sequence[str]] = None,
        ramp_keys: Optional[Mapping[str, str]] = None,
        conditioning_layout: str = "broadcast",
        clip_level_keys: Optional[Sequence[str]] = None,
        clip_level_donor: str = "own",
    ) -> None:
        self.root_path = root_path
        self.sample_n_frames = sample_n_frames
        sample_size = tuple(sample_size) if not isinstance(sample_size, int) else (sample_size, sample_size)
        self.sample_size = sample_size
        self.is_Train = is_Train
        self.prompt_template = prompt_template
        self.label_keys = list(label_keys) if label_keys else ["au12"]
        self.prompt_templates = list(prompt_templates) if prompt_templates else [prompt_template]
        if len(self.prompt_templates) != len(self.label_keys) or len(self.label_keys) not in (1, 3):
            raise ValueError(f"label_keys {self.label_keys} and prompt_templates {self.prompt_templates} "
                             "must have the same length, 1 or 3.")
        if conditioning_layout not in ("broadcast", "thin") or (conditioning_layout == "thin" and len(self.label_keys) != 1):
            raise ValueError(f"conditioning_layout must be 'broadcast', or 'thin' with one label key; "
                             f"got {conditioning_layout!r} with {self.label_keys}.")
        self.conditioning_layout = conditioning_layout
        self.clip_level_keys = list(clip_level_keys or [])
        if any(k not in self.label_keys for k in self.clip_level_keys):
            raise ValueError(f"clip_level_keys {self.clip_level_keys} must be among label_keys {self.label_keys}.")
        if clip_level_donor not in ("own", "random") or (clip_level_donor == "random" and not self.clip_level_keys):
            raise ValueError(f"clip_level_donor must be 'own', or 'random' with clip_level_keys; got {clip_level_donor!r}.")
        self.clip_level_donor = clip_level_donor
        self._donor_rng, self._donor_pid = None, None
        self.ramp_keys = {str(e).lower(): str(k) for e, k in dict(ramp_keys or {}).items()}

        with open(os.path.join(root_path, annotation_json), "r") as fh:
            full = json.load(fh)
        if emotion_filter and emotion_filter.lower() != "all":
            self.dataset = [c for c in full if c.get("emotion", "").lower() == emotion_filter.lower()]
        else:
            self.dataset = full
        if not self.dataset:
            raise ValueError(
                f"No clips found in {annotation_json} after emotion_filter={emotion_filter!r}."
            )
        self.length = len(self.dataset)
        # Conditioning-only: these keys are fed as the clip's median label on every frame, while
        # frame selection (ordering, constant pools, bridges) keeps the per-frame values.
        self.clip_levels = [
            {k: float(np.median([frame_value(f, k) for f in c["frames"]])) for k in self.clip_level_keys}
            for c in self.dataset
        ] if self.clip_level_keys else None

        self.sequence_mode_probs = None
        self.constant_pools: Dict[str, list] = {}
        self.bridge_pairs: Dict[str, list] = {}
        if sequence_mode_probs is not None and is_Train:
            self.sequence_mode_probs = _normalize_mode_probs(sequence_mode_probs)
            if "constant" in self.sequence_mode_probs:
                order_keys = sorted({self._order_key(c) for c in self.dataset})
                for key in order_keys:
                    pool = _build_constant_pool(
                        [[frame_value(f, key) for f in c["frames"]] for c in self.dataset],
                        sample_n_frames,
                        np.linspace(0.0, 1.0, constant_levels).tolist(),
                        constant_level_tolerance,
                    )
                    if not pool:
                        raise ValueError(
                            f"No clip has {sample_n_frames} frames within ±{constant_level_tolerance} "
                            f"of any of {constant_levels} levels of {key!r}; cannot build constant sequences."
                        )
                    self.constant_pools[key] = pool
            if "bridge" in self.sequence_mode_probs:
                low, *highs = (e.lower() for e in bridge_emotions)
                if not highs:
                    raise ValueError(f"bridge_emotions needs a low and at least one high emotion, got {bridge_emotions}.")
                for high in highs:
                    pairs = _build_bridge_pairs(
                        [c["actor"] for c in self.dataset], [c.get("emotion", "") for c in self.dataset], low, high
                    )
                    if not pairs:
                        raise ValueError(f"No actor has both {low!r} and {high!r} clips; cannot build bridge sequences.")
                    self.bridge_pairs[high] = pairs

        self.ramp_indices = None
        if ramp_emotions is not None:
            keep = {e.lower() for e in ramp_emotions}
            self.ramp_indices = [i for i, c in enumerate(self.dataset) if c.get("emotion", "").lower() in keep]
            if not self.ramp_indices:
                raise ValueError(f"No clips with emotion in {sorted(keep)} for ramp/permuted sequences.")
            self.ramp_index_set = set(self.ramp_indices)

        self.pixel_transforms = [
            transforms.Resize(sample_size),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True),
        ]

        self.tokenizer = CLIPTokenizer.from_pretrained(clip_model_path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(clip_model_path, subfolder="text_encoder")
        self.text_encoder.eval()
        for p in self.text_encoder.parameters():
            p.requires_grad_(False)

    def __len__(self) -> int:
        return self.length

    @staticmethod
    def _frame_intensity(frame_meta) -> float:
        return frame_value(frame_meta, "au12")

    def _order_key(self, clip) -> str:
        """The field this clip's frames are ordered by (``ramp_keys`` of its emotion, else au12)."""
        return self.ramp_keys.get(clip.get("emotion", "").lower(), "au12")

    def _level_sources(self, clip_indices) -> Dict[int, int]:
        """For each source clip, the clip whose clip-level labels it gets: itself, or a random donor."""
        if self.clip_level_donor == "own":
            return {c: c for c in clip_indices}
        if self._donor_rng is None or self._donor_pid != os.getpid():  # one stream per worker process
            self._donor_rng = random.Random(torch.initial_seed() + DONOR_SEED_OFFSET)
            self._donor_pid = os.getpid()
        return {c: self._donor_rng.randrange(self.length) for c in dict.fromkeys(clip_indices)}

    def _labels(self, clip_idx: int, frame_idx: int, level_clip: Optional[int] = None) -> List[float]:
        """The conditioning values of one frame: its own labels, or a clip's level on clip_level_keys
        (its own clip's, or ``level_clip``'s)."""
        meta = self.dataset[clip_idx]["frames"][frame_idx]
        levels = self.clip_levels[clip_idx if level_clip is None else level_clip] if self.clip_levels else {}
        return [levels[k] if k in levels else frame_value(meta, k) for k in self.label_keys]

    def _sample_sequence_mode(self) -> str:
        modes = list(self.sequence_mode_probs)
        return random.choices(modes, weights=[self.sequence_mode_probs[m] for m in modes])[0]

    def _clip_intensities(self, idx: int, key: Optional[str] = None) -> List[float]:
        """The clip's per-frame values of ``key`` (default: the clip's own ordering key)."""
        key = key or self._order_key(self.dataset[idx])
        return [frame_value(f, key) for f in self.dataset[idx]["frames"]]

    def _train_frames(self, idx: int, mode: str) -> List[Tuple[int, int]]:
        """(clip index, frame index) of each frame of a training sequence of ``mode``."""
        if mode == "constant":
            keys = sorted(self.constant_pools)
            key = keys[0] if len(keys) == 1 else random.choice(keys)
            clip_idx, frames = _select_constant_frames(self.constant_pools[key], self.sample_n_frames)
            return [(clip_idx, i) for i in frames]
        if mode == "bridge":
            highs = list(self.bridge_pairs)
            high = highs[0] if len(highs) == 1 else random.choice(highs)
            clips = _select_bridge_clips(self.bridge_pairs[high])
            key = self._order_key(self.dataset[clips[1]])  # order both clips by the high emotion's key
            picks = _select_bridge_progression(*(self._clip_intensities(c, key) for c in clips), self.sample_n_frames)
            return [(clips[side], i) for side, i in picks]
        if self.ramp_indices is not None and idx not in self.ramp_index_set:
            idx = random.choice(self.ramp_indices)
        select = _select_permuted_progression if mode == "permuted" else _select_intensity_progression
        return [(idx, i) for i in select(self._clip_intensities(idx), self.sample_n_frames)]

    def _load_clip(self, idx: int):
        if self.is_Train:
            mode = "ramp"
            if self.sequence_mode_probs is not None:
                mode = self._sample_sequence_mode()
            picks = self._train_frames(idx, mode)
            src = self._level_sources([c for c, _ in picks])
            chosen_intensities = [self._labels(c, i, src[c]) for c, i in picks]
        else:
            clip = self.dataset[idx]
            frame_intensities = self._clip_intensities(idx)
            target_list = clip.get("intensity_list")
            src = self._level_sources([idx])[idx]
            if target_list is None:
                chosen_indices = _select_intensity_progression(frame_intensities, self.sample_n_frames)
                chosen_intensities = [self._labels(idx, i, src) for i in chosen_indices]
            else:
                if isinstance(target_list, str):
                    target_list = json.loads(target_list)
                if len(target_list) != self.sample_n_frames:
                    raise ValueError(
                        f"Clip {clip.get('clip_id')} has intensity_list of length "
                        f"{len(target_list)}, expected {self.sample_n_frames}."
                    )
                # MEAD happy clips rarely reach AU12 ≈ 0; argmin-matching targets to frames
                # collapses several slots onto the same image. Keep a visual low→high ramp for
                # pixels, but feed the fixed target_list into the conditioning channels.
                chosen_indices = _select_intensity_progression(
                    frame_intensities, self.sample_n_frames
                )
                # Several label keys: the targets drive the channel this clip is ordered by (e.g.
                # smile for happy); the other channels carry the shown frames' own labels.
                key = self._order_key(clip)
                if key not in self.label_keys:
                    raise ValueError(f"intensity_list targets the ordering key {key!r}, not in label_keys {self.label_keys}.")
                col = self.label_keys.index(key)
                chosen_intensities = []
                for t, i in zip(target_list, chosen_indices):
                    row = self._labels(idx, i, src)
                    row[col] = float(t)
                    chosen_intensities.append(row)
            picks = [(idx, i) for i in chosen_indices]

        clip_indices = list(dict.fromkeys(c for c, _ in picks))
        caption = self.dataset[clip_indices[0]].get("caption", "A portrait photograph of a person.")
        clip_id = "+".join(self.dataset[c].get("clip_id", f"clip_{c}") for c in clip_indices)
        chosen_paths = [os.path.join(self.root_path, self.dataset[c]["frames"][i]["path"]) for c, i in picks]
        images = []
        for path in chosen_paths:
            img = cv2.imread(path)
            if img is None:
                raise FileNotFoundError(f"Could not read frame at {path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
        pixel_values = np.stack(images, axis=0)
        pixel_values = torch.from_numpy(pixel_values).permute(0, 3, 1, 2).contiguous() / 255.0

        intensity_values = torch.tensor(chosen_intensities, dtype=torch.float32)  # [f, len(label_keys)]
        return pixel_values, caption, intensity_values, clip_id

    def get_batch(self, idx: int):
        pixel_values, caption, intensity_values, clip_id = self._load_clip(idx)

        H, W = self.sample_size
        camera_embedding = build_conditioning(
            intensity_values, self.tokenizer, self.text_encoder, H, W,
            prompt_templates=self.prompt_templates, device=intensity_values.device,
            layout=self.conditioning_layout,
        )  # [f, 6, H, W]

        return pixel_values, caption, camera_embedding, intensity_values, clip_id

    def __getitem__(self, idx: int):
        attempt_idx = idx
        last_err = None
        for _ in range(8):
            try:
                pixel_values, caption, camera_embedding, intensity_values, clip_id = self.get_batch(attempt_idx)
                break
            except Exception as e:
                last_err = e
                attempt_idx = random.randint(0, self.length - 1)
        else:
            raise RuntimeError(f"Failed to load any sample after retries; last error: {last_err}")

        for transform in self.pixel_transforms:
            pixel_values = transform(pixel_values)

        return dict(
            pixel_values=pixel_values,
            text=caption,
            camera_embedding=camera_embedding,
            intensity_values=intensity_values,
            clip_name=clip_id,
        )
