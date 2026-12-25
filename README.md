# vsvosr2

[VOSR 2.0](https://github.com/cswry/VOSR) one-step diffusion super-resolution as a VapourSynth filter. VOSR is an
image model: every frame is restored on its own. NVIDIA CUDA only.

The package wraps the inference code of VOSR (Apache-2.0), included unmodified in `vsvosr2/upstream` (commit
`516f292`, only the files the one-step inference needs; see `vsvosr2/upstream/LICENSE`). `models/rmsnorm.py` of
VOSR is under another licence and is not included: `vsvosr2/rmsnorm.py` provides the `RMSNorm` the DiT imports.
The DINOv2 model code (`facebookresearch/dinov2`, commit `7764ea0`, Apache-2.0) is included in
`vsvosr2/upstream_dinov2` (layers and the vision transformer, unmodified).

## Usage

```python
import vapoursynth as vs
import vsvosr2

core = vs.core
clip = core.bs.VideoSource("input.mkv")
clip = clip.resize.Bicubic(format=vs.RGBS, matrix_in_s="470bg")
clip = vsvosr2.vosr2(clip, scale=2)
clip = clip.resize.Bicubic(format=vs.YUV420P10, matrix_s="709")
clip.set_output()
```

- Input: progressive RGB, 8 to 16 bit integer, RGBH or RGBS. The output has the same format. Deinterlace first.
- Size: `scale` 1 (restore only), 2, 3 or 4; the output is exactly `scale` times the input.
- Every frame uses the same noise (`seed`), so a frame depends only on its own input: the output is the same for
  linear reading, random access and any split of the clip.
- `precision="bf16"` (default) is about twice as fast as `"fp32"` and needs less video memory.
- `color_match="wavelet"` (default) keeps colors and brightness of the input, `"adain"` matches mean and deviation
  per channel, `"off"` keeps the colors of the model.
- The upstream code marks the DiT blocks for `torch.compile`. The package runs them as plain functions unless
  `compile=True`: compiling is about 20 % faster in bf16, but needs `triton` (`triton-windows` on Windows), and the
  first frame of every size waits for the compilation. The two give slightly different (rounding) output.

All parameters are described in the docstring of `vosr2()`.

## Parameters

`vsvosr2.vosr2(clip, scale=2, seed=42, color_match="wavelet", precision="bf16", compile=False, device_index=0, model_dir=None, auto_download=False, debug=False)`

| Parameter | Default | Meaning |
|---|---|---|
| `clip` |  | progressive RGB clip, 8 to 16 bit integer, RGBH or RGBS; the output has the same format. |
| `scale` | `2` | 1 (restore only), 2, 3 or 4; the input is resized with bicubic to the output size first. |
| `seed` | `42` | seed of the noise; every frame uses the same noise, so the output of a frame depends only on that frame. |
| `color_match` | `"wavelet"` | 'wavelet' takes the low frequencies (colors, brightness) from the input, 'adain' matches mean and deviation per channel, 'off' keeps the colors of the model. |
| `precision` | `"bf16"` | 'bf16' (about twice as fast, less video memory) or 'fp32'. |
| `compile` | `False` | run the DiT blocks through torch.compile as the upstream code does: about 20 % faster in bf16, but needs triton (triton-windows on Windows), and the first frame of every size waits for the compilation. The output differs slightly (rounding) from compile=False. |
| `device_index` | `0` | CUDA device. |
| `model_dir` | `None` | folder with the model files; default `vsvosr2/models` inside the package. |
| `auto_download` | `False` | download missing model files from Hugging Face on first use. |
| `debug` | `False` | print the upstream output to stderr; without it the upstream output is discarded. |

## How it works

The input is resized with bicubic to the output size and encoded by the Qwen-Image VAE. The DiT runs on square
latent tiles of 512 output pixels (its training size) with Gaussian blending; every tile gets DINOv2 features of its
own input crop. The VAE decodes the whole frame. Sides that are not divisible by 16 are mirrored outwards and the
result is cropped back. The upstream DiT only accepts square inputs, so frames are always tiled.

## Models

Model files are looked up in `model_dir` (default `vsvosr2/models`):

```
models/
├── vosr2/ema_model.safetensors                     (5.6 GB, float32; bfloat16 works as well)
├── qwen_vae/config.json
├── qwen_vae/diffusion_pytorch_model.safetensors    (0.2 GB)
└── dinov2_vitl14_pretrain.pth                      (1.2 GB)
```

Nothing is downloaded unless asked for:

```
python -m vsvosr2 download --model-dir D:\models
```

or `vosr2(..., auto_download=True)`. The files come from [CSWRY/VOSR](https://huggingface.co/CSWRY/VOSR)
(revision `f24b306`). The VOSR weights are Apache-2.0; the Qwen-Image VAE and DINOv2 follow their own (Apache-2.0)
terms. Generated detail is not faithful to the original and must not be treated as evidence.

## Side effects in the process

- The DINOv2 code imports its layers as `dinov2.layers`: the package adds `vsvosr2/upstream_dinov2` to `sys.path`
  when the models are loaded. Another top-level package named `dinov2` would collide.
- The models stay loaded for the lifetime of the process, one set per model folder, device, precision and
  `compile`. One frame is restored at a time in the process; the switch between compiled and plain functions
  applies to the whole process while a frame is restored.
- Without `debug`, stdout and stderr of the upstream code are discarded.

## Licence

Apache-2.0, see `LICENSE`.
