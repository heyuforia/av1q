# AV1Q

Automatically encode videos to AV1 at the best quality-to-size ratio, using VMAF to find the optimal settings for each file.

![AV1Q-Cli-Screenshot](https://raw.githubusercontent.com/heyuforia/av1q/refs/heads/main/av1q-cli.png)

## What it does

Drop videos into a folder and run the script. Each file is encoded to AV1 at a quality level that hits a target VMAF score, so there's no guessing at CRF values and no manual test encodes.

For every file:

1. **Detect scenes** and extract short samples from the most complex parts of the video
2. **Search for the optimal CQ** by encoding only those samples, measuring VMAF after each attempt
3. **Encode the full video** at the chosen CQ, then verify the final VMAF matches the target
4. **Refine** if the result missed, using the measured quality and bitrate slopes to jump straight to the corrected CQ

## Features

- **VMAF-targeted encoding.** Hits a perceptual quality target instead of a fixed CRF.
- **Resolution-aware defaults.** VMAF targets auto-select by resolution: 94 for HD, 93 for SD, 93 for 4K.
- **Bitrate floors.** Per-resolution minimums (1 Mbps at 720p, 1.8 at 1080p, 2.5 at 1440p, 4.5 at 2160p, 8 at 4320p) prevent VMAF-misleading low-bitrate encodes. They're starvation backstops, not targets. A file's resolution is the 16:9 screen its picture fills in width or height, so a widescreen film stored without its black bars (1920x800) counts as 1080p, and a portrait clip counts like its landscape twin.
- **Scene-based sampling.** Fast quality estimation, so the search never encodes the whole file.
- **P5 quality reporting.** The 5th-percentile worst-frame VMAF is reported next to the mean, so you can spot files whose worst moments lag.
- **SSIMULACRA2 reporting.** With sharpening off (`--sharpen 0`), every VMAF score is shown next to a GPU-computed [SSIMULACRA2](https://github.com/cloudinary/ssimulacra2) score as a second opinion. Informational only, it never influences the encode.
- **HDR and color preservation.** Carries over color primaries, transfer, matrix, and range, plus the HDR10 mastering display and content light level metadata.
- **10-bit output** by default, with film grain synthesis.
- **Hardware-accelerated decoding.** CUDA, D3D11VA (Windows), VideoToolbox (macOS), and VAAPI (Linux) speed up quality measurement and scene detection. Encoding itself is always CPU.
- **Optional auto-crop.** `--auto-crop` detects letterbox and pillarbox bars before each encode, or use the standalone `av1q-crop.py` to pre-scan a library. Confidence-gated, so ambiguous detections are never silently applied.
- **File-based caching.** Analysis and measurements are reused on later runs, and interrupted searches resume where they left off.
- **Parallel, resumable encodes.** Full encodes are split at source keyframes into pieces of about a minute, and several SVT-AV1 encoders work on one file at once on a machine with the threads for it (`--workers`), since one encoder stops scaling at about 16 cores. Sources 15 minutes and longer are always split, so an interrupted encode keeps its finished pieces instead of restarting from frame 0 (disable with `--no-resume`).
- **Batch processing** with recursive subdirectory support.
- **Cross-platform.** Windows, macOS, Linux.

## Requirements

- **Python 3.8+**
- **ffmpeg** and **ffprobe**, built with:
  - `libsvtav1` (SVT-AV1 encoder)
  - `libvmaf` (VMAF quality metrics)

Most ffmpeg builds from [gyan.dev](https://www.gyan.dev/ffmpeg/builds/) (Windows) or [BtbN](https://github.com/BtbN/FFmpeg-Builds/releases) (Linux/Windows) include both. On macOS: `brew install ffmpeg`.

av1q uses the ffmpeg on your PATH by default. To run a specific build instead, put `ffmpeg` and `ffprobe` together in a folder named `ffmpeg` next to `av1q.py`. Both files have to be in that folder, otherwise av1q falls back to PATH. When a local build is used, its folder is printed at the top of the run. At startup av1q asks the build it found for its encoder and filter lists, and stops with a message naming what is missing if `libsvtav1` or `libvmaf` is not there.

### Optional

- [colorama](https://pypi.org/project/colorama/) for Windows terminal colors (`pip install colorama`). Works without it.
- [FFVship](https://codeberg.org/Line-fr/Vship) powers the SSIMULACRA2 info scores. On Windows it downloads automatically on first run, picking the build that matches your GPU (NVIDIA, AMD, or generic Vulkan). Without it the SSIMULACRA2 column disappears and everything else works the same.
- GPU VMAF scoring on NVIDIA cards. On Windows with an NVIDIA card, av1q downloads a second, small ffmpeg on first run (about 12 MB, checksum verified) and uses it only to compute VMAF scores on the card. In a first test that was about 1.8 times faster, with scores that match the CPU. No official ffmpeg build includes the GPU VMAF filter yet, so it comes from [av1q-gpu-vmaf](https://github.com/heyuforia/av1q-gpu-vmaf), built in the open from the official sources. Your encodes still use your own ffmpeg. If the download fails, or on any other card, VMAF is computed on the CPU as before.

## Usage

**Basic.** Processes all videos in `./Video Input`, outputs to `./AV1 Output`:

```
python av1q.py
```

**Custom directories:**

```
python av1q.py -i /path/to/videos -o /path/to/output
```

**Override quality target and encoding speed:**

```
python av1q.py --vmaf 95 --preset 6
```

**Start the search at a known CQ.** When run in a terminal, the script asks once at startup:

```
Seed CQ 18–38 (Enter = auto):
```

Press Enter for the automatic seed, or type a CQ to start every file's search there. This helps when a batch of similar clips all land around the same value, since a good seed can collapse the search to a single encode. The seed is only a starting point: VMAF is still measured and the search still corrects a wrong guess. `--seed-cq 24` does the same without the prompt, and piped or scripted runs skip the prompt entirely.

A seed alone won't redo files that a previous run already encoded, since their finished search result is reused. When a seed is given in a terminal, typed at the prompt or passed with `--seed-cq`, av1q lists those files and asks once whether to re-encode them with a fresh search from the seed or keep the previous results. Saying yes clears their search results but keeps their scene analysis, so the redo skips the scan.

**Encode at a fixed CQ.** When you already know the CQ you want, `--force-cq` skips the search entirely and encodes each file at exactly that value, with no sampling, no VMAF measurement, and no refinement:

```
python av1q.py --force-cq 33
```

Finished files are remembered and skipped on later runs, and outputs at different forced values sit side by side in the output folder, where a later normal run of the same file leaves them, so encoding a small ladder like 30, 33, 36 is an easy way to compare quality by eye. The chosen value is treated as final, so the output is kept even when it ends up larger than the source.

**Auto-crop letterboxed or pillarboxed videos:**

```
python av1q.py --auto-crop
```

Before each encode the script samples 8 short windows, detects black bars, and applies the crop if the detection is confident. Results are saved as sidecars in the `_cache/_crop` folder next to the script, named after each video, so re-runs reuse them and your video folders stay clean. Low-confidence detections (dark sources, mixed aspect ratios, rotated phone video) are saved for manual review but never auto-applied, and a sidecar that is present but not applied says why on the encode's crop line. Pass `--no-crops` to ignore sidecars entirely.

To pre-scan a whole library before encoding, so you can review borderline sidecars first, the companion `av1q-crop.py` runs the same detection standalone and writes the same sidecar format:

```
python av1q-crop.py
python av1q.py
```

**Sharpening.** By default ffmpeg's CAS (Contrast Adaptive Sharpening) filter sharpens the picture at strength 0.5 before the encoder sees it, for a crisper look. Pick another strength from 0 to 1, or turn it off:

```
python av1q.py --sharpen 0.3
python av1q.py --sharpen 0
```

 VMAF is measured against the source sharpened the same way, so the quality target still means what it says. Measured against the original, the standard VMAF model would score the sharpening itself as a quality gain, and the search would spend that gain on a lower quality setting. The encoder has to keep the added edge detail, so expect larger files at the same target wherever VMAF sets the size; where the bitrate floor sets it, the size stays the same. Sharpened outputs carry `_sharp0.5` in their name and sit beside unsharpened ones, so the two are easy to compare by eye. The SSIMULACRA2 column is off on a sharpened run, and one line at the top of the run says so: FFVship reads both files as they are and cannot sharpen the source side, so it would count the sharpening as damage.

### Options

| Flag | Default | Description |
|---|---|---|
| `-i`, `--input` | `./Video Input` | Input directory |
| `-o`, `--output` | `./AV1 Output` | Output directory |
| `--vmaf` | Auto by resolution | Target VMAF score |
| `--preset` | `4` | SVT-AV1 preset (0-10, lower = slower + better) |
| `--min-cq` | `18` | Minimum CQ (highest quality bound) |
| `--max-cq` | `38` | Maximum CQ (lowest quality bound) |
| `--film-grain` | `24` | Film grain synthesis level (0-50) |
| `--sharpen` | `0.5` | Sharpen the picture before encoding with ffmpeg's CAS filter at this strength (0-1, 0 = off) |
| `--samples` | `8` | Base number of sample segments, scales up with duration |
| `--seed-cq` | Prompted / auto | Starting CQ for the search (skips the interactive prompt) |
| `--force-cq` | | Encode at exactly this CQ, skipping sampling, search, VMAF, and refinement |
| `--no-10bit` | | Disable forced 10-bit encoding |
| `--no-recurse` | | Don't process subdirectories |
| `--overwrite` | | Encode every file again, finished ones included, reusing no encode an earlier run made |
| `--dry-run` | | Find optimal CQ but skip final encoding |
| `--auto-crop` | | Detect letterbox/pillarbox inline before each encode |
| `--no-crops` | | Ignore crop sidecars (auto-applied by default) |
| `--workers` | One per 16 logical threads | Encoders run side by side, each on its own piece of the file |
| `--no-resume` | | Encode every file in one piece by one encoder, with no resume after an interruption |

## How it works

The search is adaptive, similar to Newton's method: it converges on the right CQ in 2 to 4 iterations instead of testing every value.

1. **Analyze.** Scene detection finds visually distinct segments, and packet-size analysis ranks them by complexity. The scene scan decodes at a reduced resolution, and the ranking reads the container without decoding, so this stays fast on long 4K sources. The analysis is stored once per source and reused by every later run.
2. **Sample.** The runtime is split into equal slots, and the most complex scene in each slot is cut out, so a long shot gets as many samples as the time it fills. The pieces are concatenated into one short clip. A clip can only start on a keyframe, so a scene with no keyframe near its start is cut from the keyframe before it, and its clip opens with a few seconds of the shot before. The number of scenes sampled grows with duration, so a feature-length film is represented as well as a short one. Files roughly 15 to 60 seconds long get a smaller plan of 3 scenes at 2 seconds each. Files at 15 seconds and under skip sampling and search on the full file, where a probe would cover most of the file anyway.
3. **Search.** The sample is encoded at a seed CQ derived from the source's bitrate headroom over the floor, VMAF is measured, and the next CQ is estimated from the slope of quality against CQ. The search also tracks the bitrate floor and estimates a ceiling from the measured data, so it never jumps past it. When the floor is the binding constraint rather than VMAF, the search switches to bitrate targeting: it measures the exact bitrate decay rate for the content and interpolates to the CQ that lands on the floor.
4. **Encode.** The full video is encoded at the best CQ found, in pieces cut at source keyframes and joined with their original timestamps, several encoders at once when the machine has the threads.
5. **Verify and refine.** Full-file VMAF and bitrate are checked against their targets. P5 is measured and reported but is not a gate. A miss in either direction triggers a corrective re-encode: a shortfall lowers the CQ, while VMAF landing well above target with bitrate headroom to spare raises it to reclaim wasted bitrate. Each jump is sized from the measured slopes and converges in 1 or 2 passes. A re-encode predicted to trim less than about 3% of bitrate is skipped as costing more than it saves.
6. **Calibrate.** Sample-to-full deltas (bitrate ratio, VMAF offset, quality slope, bitrate decay) are cached per file and rolled into cross-file averages. Re-runs of the same file, and new files once a few have been processed, aim at the right CQ on the first probe. The cross-file averages live in the `_learned` folder next to the script, apart from `_cache`, so clearing the cache keeps what past encodes taught. Delete `_learned` to start fresh.

Files that end up larger after encoding are deleted automatically, and later runs skip them instead of encoding them again with the same settings. Forced encodes are the exception and are always kept.

## License

MIT
