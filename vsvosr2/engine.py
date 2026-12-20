"""Model loading and the restoration of one frame.

VOSR 2.0 restores an image in one step: the input, already resized to the output size, is encoded by the VAE, the
DiT predicts the clean latent from that latent, Gaussian noise and DINOv2 features of the input, and the VAE decodes
the result. The DiT runs on square latent tiles (64 latent pixels = 512 output pixels, the training size) blended
with Gaussian weights; every tile gets DINOv2 features of its own input crop. The VAE always sees the whole frame.

Every frame starts from the same noise (a generator seeded with `seed`), so a frame depends only on its own input.
"""

from __future__ import annotations

import contextlib
import os
import sys
import types
from dataclasses import dataclass
from threading import Lock

import numpy as np
import torch
import torch.nn.functional as F

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
DINOV2_DIR = os.path.join(PACKAGE_DIR, "upstream_dinov2")
MODEL_DIR = os.path.join(PACKAGE_DIR, "models")
MODEL_REPO = "CSWRY/VOSR"
MODEL_REVISION = "f24b3061b7f350b81e1907bdcfc27f71fb4ff3f3"
# local path below the model folder -> path in the Hugging Face repository
MODEL_FILES = {
    "vosr2/ema_model.safetensors": "VOSR2/checkpoints/ema_model.safetensors",
    "qwen_vae/config.json": "Qwen-Image-vae-2d/config.json",
    "qwen_vae/diffusion_pytorch_model.safetensors": "Qwen-Image-vae-2d/diffusion_pytorch_model.safetensors",
    "dinov2_vitl14_pretrain.pth": "torch_cache/checkpoints/dinov2_vitl14_pretrain.pth",
}
PRECISIONS = {"bf16": torch.bfloat16, "fp32": torch.float32}

# VOSR2/args.json
DIT_CONFIG = dict(input_size=64, patch_size=2, in_channels=32, out_channels=16, hidden_size=1536, depth=36, num_heads=24,
                  mlp_ratio=4, z_dims=1024, encdim_ratio=3, auxiliary_time_cond=False, use_qknorm=True, use_swiglu=True,
                  use_rope=True, use_rmsnorm=True, wo_shift=False, num_fused_layers=1)
DINOV2_SIZE = 448
DINOV2_LAYER = 17
TILE = 512
TILE_OVERLAP = 32
AE_FACTOR = 8
SIZE_MULTIPLE = AE_FACTOR * DIT_CONFIG["patch_size"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Params:
    """What the loaded models depend on; seed and color matching are per call."""
    model_dir: str
    device_index: int
    precision: str
    compile: bool
    debug: bool


@contextlib.contextmanager
def quiet(show: bool = False):
    """Upstream code prints to stdout, which belongs to the video when vspipe writes to a pipe.

    With show the output goes to stderr; otherwise stdout and stderr are discarded: a viewer that hands its output to
    a hidden console can block on these writes from a frame thread.
    """
    if show:
        with contextlib.redirect_stdout(sys.stderr):
            yield
        return
    with open(os.devnull, "w", encoding="utf-8") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        yield


def model_url(path: str) -> str:
    return f"https://huggingface.co/{MODEL_REPO}/resolve/{MODEL_REVISION}/{MODEL_FILES[path]}"


def missing_files(model_dir: str) -> list[str]:
    return [p for p in MODEL_FILES if not os.path.isfile(os.path.join(model_dir, p))]


def download(model_dir: str | None = None) -> None:
    """Download the missing model files from Hugging Face into `model_dir`."""
    import shutil

    from huggingface_hub import hf_hub_download

    target = model_dir or MODEL_DIR
    for path in missing_files(target):
        print(f"downloading {path} ...", file=sys.stderr)
        cached = hf_hub_download(MODEL_REPO, MODEL_FILES[path], revision=MODEL_REVISION)
        dest = os.path.join(target, path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(cached, dest + ".part")
        os.replace(dest + ".part", dest)


def _import_upstream():
    """The DiT imports `.rmsnorm`; that name gets this package's own RMSNorm before the first import."""
    from . import rmsnorm

    sys.modules.setdefault(f"{__package__}.upstream.models.rmsnorm", rmsnorm)
    from .upstream import tiled_vae
    from .upstream.models import lightningdit, swiglu_ffn
    from .upstream.models.qwenimage_vae2d import AutoencoderKLQwenImage2D

    if not _compiled:
        for module in (lightningdit, swiglu_ffn):
            _collect_compiled(module)
    return lightningdit.LightningDiT, AutoencoderKLQwenImage2D, tiled_vae


# (owner, attribute, compiled function, original function) for every `@torch.compile` in the upstream modules
_compiled: list[tuple[object, str, object, object]] = []


def _collect_compiled(module: types.ModuleType) -> None:
    def original(obj):
        return getattr(obj, "_torchdynamo_orig_callable", None)

    for name, obj in list(vars(module).items()):
        if (fn := original(obj)) is not None:
            _compiled.append((module, name, obj, fn))
        elif isinstance(obj, type) and obj.__module__ == module.__name__:
            for attr, member in list(vars(obj).items()):
                if (fn := original(member)) is not None:
                    _compiled.append((obj, attr, member, fn))


def _use_compiled(on: bool) -> None:
    """Switch the upstream functions between their `@torch.compile` form (needs Triton) and the plain functions."""
    for owner, name, compiled, original in _compiled:
        setattr(owner, name, compiled if on else original)


def triton_available() -> str | None:
    """None if torch.compile can use Triton, otherwise the reason."""
    try:
        import triton  # noqa: F401
    except ImportError:
        return "compile=True needs the triton package (triton-windows on Windows)"
    return None


def _load_dinov2(path: str, device: torch.device) -> torch.nn.Module:
    """DINOv2 ViT-L/14 as the upstream hub entry builds it, weights from a local file."""
    if DINOV2_DIR not in sys.path:
        sys.path.insert(0, DINOV2_DIR)  # the DINOv2 code imports its layers as `dinov2.layers`
    from dinov2.models import vision_transformer as vits

    model = vits.vit_large(img_size=518, patch_size=14, init_values=1.0, ffn_layer="mlp", block_chunks=0,
                           num_register_tokens=0, interpolate_antialias=False, interpolate_offset=0.1)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.head = torch.nn.Identity()
    model.blocks = model.blocks[:DINOV2_LAYER + 1]  # only the features after block 17 are used
    return model.to(device).eval().requires_grad_(False)


class Engine:
    def __init__(self, params: Params):
        self.params = params
        self.device = torch.device("cuda", params.device_index)
        self.dtype = PRECISIONS[params.precision]
        self.ae_args = types.SimpleNamespace(ae_type="qwen")
        d = params.model_dir
        with quiet(params.debug), torch.cuda.device(self.device):
            LightningDiT, Vae, self.tiled_vae = _import_upstream()
            from safetensors.torch import load_file

            self.vae = Vae.from_pretrained(os.path.join(d, "qwen_vae")).to(self.device).eval().requires_grad_(False)
            self.venc = _load_dinov2(os.path.join(d, "dinov2_vitl14_pretrain.pth"), self.device)
            dit = LightningDiT(**DIT_CONFIG)
            dit.load_state_dict(load_file(os.path.join(d, "vosr2/ema_model.safetensors")), strict=True)
            dit = dit.to(self.device, dtype=self.dtype).eval().requires_grad_(False)
            dit.forward = dit.forward_flexible
            self.dit = dit
        self.mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=self.device).view(1, 3, 1, 1)

    def _features(self, x: torch.Tensor) -> list[torch.Tensor]:
        """DINOv2 tokens after block 17 for an input in -1..1, resized to 448x448."""
        raw = (0.5 * x + 0.5) * 255
        raw = F.interpolate(raw / 255.0, DINOV2_SIZE, mode="bicubic").clip(0.0, 1.0)
        raw = (raw - self.mean) / self.std
        v = self.venc
        tokens = v.prepare_tokens_with_masks(raw, None)
        for block in v.blocks:
            tokens = block(tokens)
        return [tokens[:, 1:]]

    def _restore(self, x: torch.Tensor, seed: int) -> torch.Tensor:
        tv = self.tiled_vae
        lat, lat_mean, lat_std = tv.encode_latent(self.vae, x, self.ae_args, self.device, True)
        b, lc, lh, lw = lat.shape
        ps = DIT_CONFIG["patch_size"]
        lt = max((TILE // AE_FACTOR // ps) * ps, ps)
        overlap = max(TILE_OVERLAP // AE_FACTOR, lt // 8)
        lt = min(lt, min(lh, lw))
        overlap = min(overlap, lt - 1)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        z = torch.randn(lat.shape, generator=gen, device=self.device, dtype=lat.dtype)
        t_cur = torch.ones(b, device=self.device)
        t_nxt = torch.zeros(b, device=self.device)
        if lh <= lt and lw <= lt:  # square frame within one tile
            u = self.dit(torch.cat([lat, z], 1), t_cur, t_nxt, self._features(x))
            return tv.decode_latent(self.vae, z - u, self.ae_args, lat_mean, lat_std)
        h_pos = tv._make_tile_grid(lh, lt, overlap)
        w_pos = tv._make_tile_grid(lw, lt, overlap)
        weight = tv._gaussian_weights(lt, lt, lc, self.device)
        # all tile features first, then the DiT passes, as in the upstream inference
        features = {}
        for hi in h_pos:
            for wi in w_pos:
                features[hi, wi] = self._features(
                    x[:, :, hi * AE_FACTOR:min((hi + lt) * AE_FACTOR, x.shape[2]), wi * AE_FACTOR:min((wi + lt) * AE_FACTOR, x.shape[3])])
        u_acc = torch.zeros_like(lat)
        w_acc = torch.zeros_like(lat)
        for hi in h_pos:
            for wi in w_pos:
                he, we = hi + lt, wi + lt
                u = self.dit(torch.cat([lat[:, :, hi:he, wi:we], z[:, :, hi:he, wi:we]], 1), t_cur, t_nxt, features[hi, wi])
                u_acc[:, :, hi:he, wi:we] += u * weight
                w_acc[:, :, hi:he, wi:we] += weight
        z = z - (t_cur[0] - t_nxt[0]) * (u_acc / w_acc)
        return tv.decode_latent(self.vae, z, self.ae_args, lat_mean, lat_std)

    def frame(self, lq: np.ndarray, seed: int, color_mode: str) -> np.ndarray:
        """(h, w, 3) float32 RGB in 0..1 at the output size -> restored frame of the same shape."""
        h, w = lq.shape[:2]
        with _gpu_lock, quiet(self.params.debug), torch.cuda.device(self.device), torch.no_grad(), \
                torch.autocast("cuda", dtype=self.dtype, enabled=self.dtype != torch.float32):
            _use_compiled(self.params.compile)
            x = torch.from_numpy(lq).permute(2, 0, 1)[None].to(self.device) * 2 - 1
            ph, pw = -h % SIZE_MULTIPLE, -w % SIZE_MULTIPLE
            if ph or pw:
                x = F.pad(x, (0, pw, 0, ph), mode="reflect")
            sr = self._restore(x, seed)[:, :, :h, :w]
            sr = (sr[0].float().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy()
        return color_match(sr, lq, color_mode)


def color_match(sr: np.ndarray, lq: np.ndarray, mode: str) -> np.ndarray:
    """'wavelet': low frequencies (Gaussian, sigma 5) from the input; 'adain': mean and deviation per channel; 'off'."""
    if mode == "wavelet":
        import cv2

        return np.clip(cv2.GaussianBlur(lq, (0, 0), 5) + sr - cv2.GaussianBlur(sr, (0, 0), 5), 0.0, 1.0)
    if mode == "adain":
        m_t, s_t = sr.mean((0, 1)), sr.std((0, 1), ddof=1) + 1e-5
        m_s, s_s = lq.mean((0, 1)), lq.std((0, 1), ddof=1) + 1e-5
        return np.clip((sr - m_t) / s_t * s_s + m_s, 0.0, 1.0)
    return sr


_engines: dict[Params, Engine] = {}
_engines_lock = Lock()
# one frame at a time on the GPU, for all engines: the compile switch is process-wide
_gpu_lock = Lock()


def get_engine(params: Params) -> Engine:
    """One set of models on the GPU per parameter set, shared by all calls in the process."""
    with _engines_lock:
        if params not in _engines:
            _engines[params] = Engine(params)
        return _engines[params]
