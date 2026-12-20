"""vsvosr2: VOSR 2.0 one-step diffusion image super-resolution for VapourSynth, frame by frame."""

from __future__ import annotations

import os

import vapoursynth as vs

__version__ = "0.1.0"

PRECISIONS = ("bf16", "fp32")
COLOR_MATCH = ("wavelet", "adain", "off")
SCALES = (1, 2, 3, 4)


def download(model_dir: str | None = None) -> None:
    """Download the missing model files from Hugging Face into `model_dir` (default: `vsvosr2/models`)."""
    from . import engine

    engine.download(model_dir)


def output_size(width: int, height: int, scale: int) -> tuple[int, int]:
    """Output (width, height) `vosr2()` produces for a source of `width` x `height`."""
    return width * scale, height * scale


def vosr2(
    clip: vs.VideoNode,
    scale: int = 2,
    seed: int = 42,
    color_match: str = "wavelet",
    precision: str = "bf16",
    compile: bool = False,
    device_index: int = 0,
    model_dir: str | None = None,
    auto_download: bool = False,
    debug: bool = False,
) -> vs.VideoNode:
    """Restore and upscale a progressive RGB clip with VOSR 2.0, every frame on its own.

    :param clip:          progressive RGB clip, 8 to 16 bit integer, RGBH or RGBS; the output has the same format.
    :param scale:         1 (restore only), 2, 3 or 4; the input is resized with bicubic to the output size first.
    :param seed:          seed of the noise; every frame uses the same noise, so the output of a frame depends only
                          on that frame.
    :param color_match:   'wavelet' takes the low frequencies (colors, brightness) from the input, 'adain' matches
                          mean and deviation per channel, 'off' keeps the colors of the model.
    :param precision:     'bf16' (about twice as fast, less video memory) or 'fp32'.
    :param compile:       run the DiT blocks through torch.compile as the upstream code does: about 20 % faster in
                          bf16, but needs triton (triton-windows on Windows), and the first frame of every size waits
                          for the compilation. The output differs slightly (rounding) from compile=False.
    :param device_index:  CUDA device.
    :param model_dir:     folder with the model files; default `vsvosr2/models` inside the package.
    :param auto_download: download missing model files from Hugging Face on first use.
    :param debug:         print the upstream output to stderr; without it the upstream output is discarded.
    """
    import torch

    from .engine import MODEL_DIR, Params, get_engine, missing_files, model_url, triton_available
    from .vsutil import frame_to_rgb, is_supported, rgb_to_frame

    name = "vosr2"
    if not isinstance(clip, vs.VideoNode):
        raise vs.Error(f"{name}: clip is not a clip")
    if not is_supported(clip.format) or clip.width == 0 or clip.height == 0:
        raise vs.Error(f"{name}: only constant-format RGB clips (8 to 16 bit integer, RGBH, RGBS) are supported")
    if scale not in SCALES:
        raise vs.Error(f"{name}: scale must be one of {SCALES}")
    if min(clip.width, clip.height) * scale < 64:
        raise vs.Error(f"{name}: the output must be at least 64 pixels on both sides")
    if color_match not in COLOR_MATCH:
        raise vs.Error(f"{name}: color_match must be one of {COLOR_MATCH}")
    if precision not in PRECISIONS:
        raise vs.Error(f"{name}: precision must be one of {PRECISIONS}")
    if compile and (reason := triton_available()) is not None:
        raise vs.Error(f"{name}: {reason}")
    if not torch.cuda.is_available():
        raise vs.Error(f"{name}: CUDA is not available")
    if not 0 <= device_index < torch.cuda.device_count():
        raise vs.Error(f"{name}: device_index {device_index} does not exist")

    model_dir = os.path.abspath(model_dir or MODEL_DIR)
    missing = missing_files(model_dir)
    if missing and auto_download:
        download(model_dir)
    elif missing:
        hints = "; ".join(f"{f} ({model_url(f)})" for f in missing)
        raise vs.Error(f"{name}: model file not found in {model_dir!r}: {hints}. Use auto_download=True or vsvosr2.download().")

    width, height = output_size(clip.width, clip.height, scale)
    params = Params(model_dir=model_dir, device_index=device_index, precision=precision, compile=compile, debug=debug)
    # bicubic with b=0, c=0.5 as in the upstream inference (PIL BICUBIC)
    lq = clip.resize.Bicubic(width, height, format=vs.RGBS, filter_param_a=0, filter_param_b=0.5)
    out = clip.std.BlankClip(width=width, height=height, keep=True).std.CopyFrameProps(clip)
    state = {}

    def inference(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        if "engine" not in state:
            state["engine"] = get_engine(params)
        src = frame_to_rgb(lq.get_frame(n))
        try:
            result = state["engine"].frame(src, seed, color_match)
        except RuntimeError as error:
            raise vs.Error(f"{name}: {error}") from error
        return rgb_to_frame(result, f.copy())

    return out.std.ModifyFrame(out, inference)
