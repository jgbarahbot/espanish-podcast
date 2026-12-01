---
name: espanish-podcast
version: 2.12.0
description: "Use when synthesizing a Spanish podcast MP3 from a script."
author: Jesus Gonzalez-Barahona
license: MIT
requires:
  - "ffmpeg; Qwen3-TTS 1.7B-Base under ~/.hermes/cache/qwen3-tts/ (default engine, --engine qwen / GPU swap) OR CosyVoice3 (Fun-CosyVoice3-0.5B-2512) under ~/.hermes/cache/cosyvoice/ (emotion variant, --engine cosy) OR piper + piper voices in ~/.hermes/cache/piper-voices/ (fallback --engine piper)"
---

# Spanish two-voice podcast

## When to Use

- A ready-made Spanish script exists and you need it as a spoken MP3.
- Any Spanish show/newsletter pipeline can call this as its audio step
  (e.g. a daily newspaper that wants a spoken version of each edition).
- NOT for: writing the script itself (the caller owns content), for English-only
  podcasts (voices are Spanish; English terms are spoken in English).

Turn a Spanish script written by the agent into ONE MP3 with two local voices
alternating (Qwen3-TTS 1.7B-Base cloned voices by default, no per-block emotion),
English terms pronounced in English, all numbers spoken in Spanish. Fully
offline.

**Division of labor:** THIS skill synthesizes audio from a given script file.
Writing the script (content, tone, length) is the calling skill's job — it
passes `--script <path>`. Keep that boundary: do not invent news content here.

## Requirements (one-time)

See "Requirements (one-time)" in the Synthesis section below: CosyVoice3
(default) or Piper (fallback). Both need `ffmpeg`.

## Script format

Plain UTF-8 text. Blocks separated by a blank line; the speaker letter goes on
the SAME line as the text:

```text
A: Bienvenidos al programa. Hoy repasamos las novedades de la semana.

B: Empecemos por la primera noticia, que llega de la comunidad.

A: Seguimos con lo segundo...
```

Rules:

- `A` and `B` are the valid markers (`C` is a legacy alias that parses as B); a block without one defaults to A.
- Optional emotion tag between marker and colon: `A [alegre]: ...`
  OR a raw English instruction: `A [Speak cheerfully and loud]: ...`
  (see Emotion section — raw English phrases pass through to
  `instruct2` as-is; unknown Spanish words fall back to neutral).
- Alternate voices block by block (A, B, A, B...) for a natural conversation.
- Natural spoken Spanish, present tense — this is speech, not an article.
- Typical length: 15-25 blocks (about 4-6 minutes at this pace).
- **Never name the narrator(s) or mention how many voices speak** — just use
  them. (Standing user rule.)

## English terms + numbers

Wrap any English word/phrase in asterisks: `*notebook*`, `*Hugging Face*`,
`*MCP*`. The pipeline applies, in order:

1. **Dictionary first.** `scripts/pron_dict.json` maps terms that do NOT get
   English pronunciation (acronyms and names Spanish speakers say
   letter-by-letter or in Spanish) to their Spanish spelling:
   `"llama.cpp" → "llama ce pe pe"`, `"GGUF" → "ge guf"`,
   `"r/LocalLLaMA" → "erre LocalLlama"`. Lookup is case-insensitive. New
   terms the user pronounces in Spanish go here.
2. **Otherwise** the asterisks are stripped and the term stays PLAIN —
   CosyVoice3 (multilingual) reads ordinary English words in English on its
   own; that path is verified and clean.

   - **CosyVoice3: do NOT use CMU/ARPAbet phoneme bracket notation**
     (`[D_E_B_A_G]`). The README's "Pronunciation Inpainting" feature is NOT
     supported by the Fun-CosyVoice3-0.5B-2512 checkpoint: the v3
     `CosyVoice-BlankEN` vocab (151,643 entries) contains ZERO bracket
     phoneme tokens, and the test proved the model reads bracket letters
     aloud or garbles the block (verified 2026-09-29 with control
     phonemes). Worse, the wetext English normalizer corrupts bracket
     strings (spaces: `[N OW1 T B UH1 K]` → `[N OW one T B UH one K]`;
     underscores: hard `AssertionError` crash). The worker runs with
     `text_frontend=False` to keep wetext out of the way.
   - **Piper fallback:** no espeak on this host, so `*terms*` also stay
     plain; Piper reads them in Spanish — acceptable degradation.
3. **Numbers are ALWAYS spoken in Spanish**, by `spanish_digits()` in
   `make_podcast.py`: `3.0` → "tres puntos cero", `45%` → "cuarenta y
   cinco por ciento", `99,99%` → "noventa y nueve punto noventa y nueve por
   ciento", `1,200` → "mil doscientos", `2.5 M` → "dos punto cinco millones",
   `1e6` → "un millón", `2026` → "dos mil veintiséis", `v2.1.4` → "ve dos
   punto uno punto cuatro" (letter v before the number), `8K` → "ocho kilas",
   `16 bits` → "dieciséis bits". Ranges `a-b` are split and converted
   separately.

## Emotion / intonation (CosyVoice engine, `--engine cosy`)

The CosyVoice engine is **CosyVoice3 (Fun-CosyVoice3-0.5B-2512)** (runs on
CPU, 24 kHz; `--engine cosy`). It **clones both voices** from reference clips. **EVERY block
goes through `inference_instruct2`** (user decision 2026-10-19): with the
current 8 s female reference, `inference_zero_shot` collapses to ~0.1 s
clips (reproduced 3/3), while instruct2 clones both voices reliably — so
untagged blocks use the neutral default phrase
`"Speak in a natural and relaxed tone."` instead of zero-shot. Emotion is
a **SHORT ENGLISH** instruction:

```text
A [Speak cheerfully and loud]: Bienvenidos a IA Abierta Hoy...
B [Speak in a clear and informative tone.]: ...
A [solemne]: Esto ha sido IA Abierta Hoy.
```

- Emotion tag on the same line: `A [tono]: texto`. Valid tones: `alegre`,
  `solemne`, `serio`, `calmo`, `sorpresa`, `curiosidad`, `urgencia`, `cierre`
  (see `INSTRUCT` in `cosyvoice_worker.py`). Unknown/absent tone → neutral
  default phrase (still via instruct2). Since v2.5.0 the podcast scripts
  TAG EVERY BLOCK with a reasonable emotion so the two voices read as a
  live conversation.
- **Instruction format (critical):** a SHORT **ENGLISH** phrase in the
  `"Speak in a … tone."` / `"Talk …"` pattern, e.g. `"Speak in a very happy
  and energetic tone."`, `"Talk slowly and crying"`, `"agitated, scared"`.
  NO Spanish, NO long sentences. The worker ALWAYS wraps the instruction in
  the OFFICIAL CosyVoice3 prefix — `You are a helpful assistant.
  <instruction><|endofprompt|>` (the exact format of `instruct_list` in
  `cosyvoice/utils/common.py`). **A bare phrase without this wrapper gets
  read out loud at the start of the block** (bug found 2026-10-19: the MP3
  began with an audible "…cheerfully and la…"). When you add/change tones or
  touch `instruct2` calls, keep both: the short-phrase pattern AND the
  prefix.
- **Verify every generated MP3 (v2.4.0):** transcribe the first and last
  blocks and check no English instruction text is audible. Tool: faster-whisper
  (model `Systran/faster-whisper-medium`, already downloaded in
  `~/.cache/huggingface`; set `HF_HUB_OFFLINE=1`) with `device="cpu"` /
  `compute_type="int8"`. Working venv as of 2026-11-03:
  `/home/jgb/tools/openvino-whisper-venv/bin/python` (faster-whisper +
  ctranslate2 4.6.0 — its ctranslate2 LACKS the OpenVINO plugin, so
  `device` must be `cpu`, not `openvino`). The older pm-env venv under
  `/home/jgb/.hermes/installs/` was gone by then; if this one disappears,
  locate any faster_whisper interpreter with
  `find /home/jgb -maxdepth 8 -name faster_whisper`. Validated 2026-11-03:
  2×17 s clips, medium int8, both blocks transcribed as clean Spanish with
  no instruction-phrase leakage (~5 min total) — this is the path to use
  for the leak check.
- **Raw English instructions in the script (v2.3.0):** instead of (or in
  addition to) the Spanish keys, a tag may be the instruction itself —
  `A [Speak cheerfully and loud]: ...`. The worker's `resolve_instruct()`
  resolves tags in three ways: (1) known Spanish key → its `INSTRUCT`
  English phrase; (2) raw English phrase (verb-led `Speak/Talk/Say/…`,
  ≤120 chars, or a short comma list like `agitated, scared`) → passed
  through verbatim; (3) anything else (Spanish words, garbage, empty) →
  the neutral default phrase, so it can never leak into the audio. The parser in
  `make_podcast.py`/`podcast_gpu.py` accepts any tag text inside `[…]`
  on the marker line (the emotion field carries it to the worker).
  PREFERRED in new scripts: write the English instruction directly in the
  tag — it is exactly what the model hears, no indirection.
- **`instruct2` clones only the TIMBRE** of the reference (not its full
  voice), so emotional blocks sound a bit less like the neutral voice —
  known, accepted.
- Voices A/B are **cloned from reference clips**
  `~/.hermes/cache/cosyvoice/refA.wav` / `refB.wav` (24 kHz). Current refs:
  A = the user's own voice (12 s, `ref_user.wav`), B = a male reference
  (voice-message clip; the current 10.3 s recording replaced C, the female
  reference `ref_F2.wav`, re-pointed twice on 2026-10-19; backups:
  `refC.wav.piper-claude.bak`, `refC.wav.ref-F.bak`).
  NEVER point refA/refB at any other clip — the 2026-10-19 bug was exactly
  this (they were stale Piper clones: `refA.wav.piper-davefx.bak`).
  `--voice-a`
  / `--voice-b` (`--voice-c` kept as a legacy alias; Piper paths) are still
  accepted as the source for regenerating the reference clips.
- **Reference loudness must be equalized:** a reference clip's
  integrated loudness leaks into the output — a quieter ref makes that
  voice's blocks quieter. On 2026-10-20 A's ref (the user's own voice, a
  low-level 12 s clip, −29 LUFS with a wide 12 dB range) was ~9 dB below C's
  (−20 LUFS), so A's blocks came out −11.6 dB (RMS) below C's (C sounded
  ~3.8× the power of A) — the user heard it as "A is quieter than C". Fix:
  loudness-normalize BOTH refs to the same target (−20 LUFS) with ffmpeg
  `loudnorm` 2-pass dynamic (never `linear_mode=` — absent in this host's ffmpeg; a flat `volume=<gain>dB` pass is the lossless "linear" equivalent for low-LRA refs); for a WIDE-range ref (high LRA) add
  `acompressor=threshold=-28dB:ratio=4:knee=6dB:attack=5:release=80` BEFORE
  the 2nd pass or the gain is peak-limited (plain 2-pass only reached
  −23 LUFS on the male clip). Pitch is preserved (autocorrelation F0: A
  102.8, C 181.8 Hz — unchanged after the fix; verify it, don't trust it).
  After the fix a CPU/fp32 A-vs-C sample landed at −18.5 dB vs −13.6 dB
  (gap 4.4 dB, within the normal male/female pitch-energy range). Backups:
  `refA.wav.bak-predyn` / `refC.wav.bak-predyn`; the untouched source clips
  are `ref_user.wav` / `ref_F2.wav`.
  (The current refB male clip is loudness-equalized to the same
  −20 LUFS target; final I=−20.0 after a dynamic 2-pass plus a flat `volume` top-up.)
- **CPU cost:** `OMP_NUM_THREADS=4` MANDATORY (the worker sets it itself,
  before importing torch — libgomp reads it at import time; a later
  `torch.set_num_threads` is too late). ~70-107 s per block on i7-12700H
  → a 4-5 min podcast (17-20 blocks) takes ~25-35 min.
- One worker process (lazy-loaded, ~1 min warmup on CPU) — never fork per
  block. Worker env: `CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4`.

## Qwen3-TTS engine (`--engine qwen` / `--engine qwen-syn`) — DEFAULT

The default engine (2026-10-24): **Qwen3-TTS-12Hz-1.7B-Base** (7.2 GB,
self-contained — the 12 Hz speech tokenizer ships inside the model dir).
It clones both voices A/B from the same reference clips (ICL mode: ref
clip + its transcript) but **has NO per-block emotion** — the Base model
has no instruction channel, so every `[emotion]` tag in the script is
silently dropped. This is the engine to use when you want the two real
voices but do not need per-block tone control.

A **second Qwen3-TTS engine** (`--engine qwen-syn`) uses the
**Qwen3-TTS-12Hz-1.7B-VoiceDesign** checkpoint (4.3 GB, a separate model
dir at `~/.hermes/cache/qwen3-tts-voicedesign/model/`). It is **100%
synthetic** — no cloning, no ref clips: each voice is described in English
(Madrid narrator, male A / female C, Castilian accent) and per-block emotion
is appended to the description in English. Output is 24 kHz mono.

| Engine | Model | Refs? | Emotion? | Use case |
|---|---|---|---|---|
| `qwen` (default) | Base 7.2 GB | refA/refB wav+txt | No (ignored) | Two real cloned voices, neutral |
| `qwen-syn` | VoiceDesign 4.3 GB | None | Yes (via description) | Described voices, per-block emotion |
| `cosy` | CosyVoice3 0.5B | refA/refB wav | Yes (instruct2) | Two cloned voices, emotion |
| `piper` | Piper .onnx | .onnx voice files | No | Fast CPU fallback |

Both Qwen3 engines output **24 kHz mono**, identical to CosyVoice, so the
assembly path (380 ms gap → `libmp3lame` MP3) is unchanged. English terms
are read natively (the model is multilingual) — no `pron_dict` needed on
this path, though `spanish_digits()` (numbers in Spanish) still applies.

### Running (both Qwen3 engines)

1. **GPU (production, the fast path) — the `hyperqwen-gpu-swap` flow.**
   A detached `systemd-run --user` job stops HyperQwen, runs the day's script
   in the `qwen3-tts:local` podman container (bf16 + SDPA, ~3-4 s/block on
   the RTX 3090 → a 4-5 min podcast in ~3-4 min total), then restarts vLLM:
   ```bash
   # clone mode (default)
   systemd-run --user --unit=gpu-swap-qwen3-podcast \
     --property=TimeoutStartSec=0 --property=KillMode=process \
     bash ~/.hermes/gpu-swaps/qwen3-podcast-gpu-swap.sh \
     /abs/path/<TODAY>.podcast.txt /abs/path/podcast.mp3
   # design mode (synthetic, emotion)
   systemd-run --user --unit=gpu-swap-qwen3-podcast \
     --property=TimeoutStartSec=0 --property=KillMode=process \
     bash ~/.hermes/gpu-swaps/qwen3-podcast-gpu-swap.sh \
     --mode design \
     /abs/path/<TODAY>.podcast.txt /abs/path/podcast.mp3
   # add `--no-publish` (4th arg) to only synth, not publish
   ```
   `qwen3-podcast-gpu-target.sh` is mode-aware: `--mode clone` mounts
   `~/.hermes/cache/qwen3-tts/model` + refs; `--mode design` mounts
   `~/.hermes/cache/qwen3-tts-voicedesign/model` (no refs). It copies in
   `qwen3_worker.py` (source of truth: this skill's `scripts/`),
   `qwen3_podcast.py` (`~/.hermes/projects/iaahoy/scripts/`), and the day's
   script, synthesizes + assembles the MP3, then (unless `--no-publish`)
   runs the project `publish.py`. **End your turn right after launching** —
   you lose your LLM in the OFF phase; the detached job finishes and
   restores vLLM on its own. See the `hyperqwen-gpu-swap` skill for the
   mechanism and the never-run-in-foreground rule.
2. **CPU (fallback, in the orchestrator): `--engine qwen` or `--engine qwen-syn`
   on `make_podcast.py`.**
   Runs the model on the host CPU (fp32, `QWEN3_DEVICE=cpu` — bf16 is
   4x SLOWER on this i7, use it only on the GPU path). Same JSON worker
   protocol. ~1-2 min/block, so a full podcast takes a long time — use it
   for short tests or single-block A/Bs, not whole episodes (the GPU path
   is the real one). Peak RSS is ~11 GiB for clone / ~8 GiB for design on
   SHORT test blocks, but memory keeps growing across a full episode: a
   18-block clone episode peaked at 21.6 GiB (2026-11-03, i7-12700H) and
   OOM-killed a 12G unit at block 3/18. Run short tests in a
   `MemoryMax=12G` systemd unit (fp32 OOMs an 8 GiB unit) and FULL
   episodes in a `MemoryMax=32G` unit,
   never inside a 4 GiB Hermes worker scope. **Validated 2026-10-25** in a
   `systemd-run --user --property=MemoryMax=12G` unit running the worker
   directly: both modes loaded and synthesized cleanly (design ~1.8G at
   load, 5.2 s + 3.8 s blocks; clone 5.3 s + 3.1 s; all 24 kHz mono,
   −19 to −25 dB RMS). An in-worker run of the same command dies with
   exit 137 at ~1.88G — that is the 4 GiB worker cap, not a model bug.
   (The `SoX could not be found!` banner on stderr is cosmetic: the 12 Hz
   tokenizer never imports sox — only the unused 25 Hz path does; synthesis
   and the JSON protocol are unaffected.)

### Worker config (`qwen3_worker.py`)

`qwen3_worker.py` (this skill's `scripts/`) is the source of truth copied
into both the container and the host CPU path. It is **mode-aware** via the
`QWEN3_MODE` env var:
- `QWEN3_MODE=clone` (default): ICL voice-clone. Config env: `QWEN3_MODEL`
  (model dir, default `/model`), `QWEN3_REFS` (refA/refB `.wav` + `.txt`),
  `QWEN3_DEVICE` (`cpu` / `cuda:0`), `QWEN3_DTYPE` (CPU: `fp32`, GPU:
  `bf16`), `QWEN3_XVEC` (0=ICL, 1=embedding-only), `QWEN3_LANG` (default
  "Spanish"). Emotion is ignored (no instruction channel).
- `QWEN3_MODE=design`: VoiceDesign synthetic. Config env: `QWEN3_MODEL`
  (the VoiceDesign checkpoint dir), `QWEN3_DEVICE`, `QWEN3_DTYPE`.
  No refs. Each voice is described in English (PROMPT_A and PROMPT_B, two
  different male Madrid narrators); per-block emotion is mapped from a
  Spanish tag to a short English phrase and appended to the description.
  `QWEN3_DO_SAMPLE=0` (default, deterministic) or `1`.

Attention is SDPA on GPU / eager on CPU — the 12 Hz tokenizer does NOT
import flash-attn (only the 25 Hz one does), so there is no flash-attn
build step. Both modes use the same `qwen3-tts:local` container image and
the same JSON protocol (`{spk, text, emotion, out}` on stdin; `ok`/`error`
on stdout).

**Reference-file procedure** — replacing/re-normalizing the ref WAVs, F0 sanity check, regenerating an episode with a new voice, per-block loudness normalization in `assemble()`, and renaming voice labels: see `references/voice-reference-files.md`.

## Synthesis

**NEVER run the CosyVoice engine from inside a Hermes worker** (any
`terminal` tool call, cron or not): worker cgroups are hard-capped at 4 GiB
(`process_registry._WORKER_MEMORY_MAX_CAP_BYTES`) and CosyVoice3 needs
~4.2 GiB RSS (up to 7.9 GiB peak with OMP=4) → OOM-kill, exit 137, OMP does
not help (it's the model weights). Two working routes:

1. **`podcast_systemd.sh` (canonical, what the iaahoy cron uses):**
   `bash ~/.hermes/projects/iaahoy/scripts/podcast_systemd.sh --script <p> --out <p.mp3>`
   → one-shot systemd user unit `iaahoy-podcast.service` with `MemoryMax=8G`;
   run it as a background terminal and poll `systemctl --user show
   iaahoy-podcast.service` (watch `MemoryCurrent`/`MemoryPeak`) and the WAV
   count in `<out>.build/`. Per-run logs: `~/.hermes/projects/iaahoy/runs/podcast-*.log`.
2. **Direct, only from a gateway-scope foreground process:**
   ```bash
   python3 <skill-dir>/scripts/make_podcast.py \
       --script <path-to-script.txt> --out <path-to-output.mp3>
   # --engine qwen     : DEFAULT — Qwen3-TTS 1.7B-Base voice-clone (CPU, no emotion)
   # --engine qwen-syn : Qwen3-TTS 1.7B-VoiceDesign synthetic (CPU, emotion via description)
   # --engine cosy     : CosyVoice3 0.5B voice-clone + emotion instruct
   # --engine piper    : old Piper-only path (no emotion, seconds, fallback)
   # --voice-a/--voice-b       : Piper .onnx paths (cosy: clip source; piper: voices)
   #                           (  --voice-c is a legacy alias of --voice-b)
   # --ref-dir/--cosy-home     : override clip dir / CosyVoice install
   # --only START END --assemble --clean : chunked synthesis helpers
   ```
   `--engine piper` fits in the 4 GiB cap, so it is the in-worker fallback.
   (Verified 2026-09-29: same 17-block script → 137 in a worker, clean run
   in a MemoryMax=8G unit.)

Success output: `OK podcast <out> (<bytes> bytes, <N> blocks, <nA> A / <nB> B, <nEmo> emotion, <engine>, <secs>s)`.

Pipeline (default `qwen`): each block → `qwen3_worker.py` (stdin JSON
protocol, `QWEN3_MODE=clone`) → voice-clone (ICL) with no emotion → wav →
concatenate with 380 ms silence → `libmp3lame` MP3 (VBR q3, 24 kHz mono).
`qwen-syn`: same worker, `QWEN3_MODE=design` → `generate_voice_design`
(description + optional emotion) → wav → same concat/MP3. CosyVoice pipeline
(`--engine cosy`): each block → `cosyvoice_worker.py` → `inference_instruct2`
for EVERY block (emotion or the neutral default phrase; zero-shot is no longer
used — it collapses on the 8 s female reference) with named params
(`tts_text=, instruct_text=, prompt_wav=, stream=False,
text_frontend=False`) → wav → same concat/MP3. Piper pipeline: piper per
block → resample 22050 Hz → same concat/MP3.

### Requirements (one-time)

- Qwen3-TTS (default, `--engine qwen`): `Qwen3-TTS-12Hz-1.7B-Base` model dir
  at `~/.hermes/cache/qwen3-tts/model/` (self-contained, 4.5 GB) + ref clips
  `refA.wav`/`refB.wav` (+ `refA.txt`/`refB.txt` transcripts) in
  `~/.hermes/cache/qwen3-tts/`; GPU via the `qwen3-tts:local` podman image,
  CPU via the `~/.hermes/venvs/qwen3tts/` venv. `ffmpeg` on PATH.
- CosyVoice3 (`--engine cosy`, emotion variant): code + model + venv under
  `~/.hermes/cache/cosyvoice/` (`~/.hermes/venvs/cosyvoice/` with torch CPU,
  `code/` incl. `third_party/Matcha-TTS`, `model_v3/` =
  Fun-CosyVoice3-0.5B-2512, 19 files), reference clips in
  `~/.hermes/cache/cosyvoice/`. NOTE: the repo moved from
  `FunAudioLLM/CosyVoice` to `QwenAudio/CosyVoice`.
- Piper (fallback `--engine piper`): `piper` in the Hermes venv, voice models
  in `~/.hermes/cache/piper-voices/` (A `es_ES-davefx-medium.onnx`, B
  `es_MX-claude-high.onnx`, 22050 Hz).
- Qwen3-TTS clone (`--engine qwen` / GPU swap): `Qwen3-TTS-12Hz-1.7B-Base`
  model dir at `~/.hermes/cache/qwen3-tts/model/` (self-contained, 7.2 GB)
  + ref clips `refA.wav`/`refB.wav` (+ `refA.txt`/`refB.txt` transcripts) in
  `~/.hermes/cache/qwen3-tts/`. GPU: the `qwen3-tts:local` podman image
  (CUDA 12.4.1 + torch 2.4.1+cu121 + qwen-tts, built from
  `~/.hermes/cache/qwen3-tts/docker-build/`); CPU worker venv
  `~/.hermes/venvs/qwen3tts/` (Python 3.12, torch CPU, qwen-tts) for
  `--engine qwen` on the host. `ffmpeg` on PATH. The 12 Hz tokenizer does
  not need flash-attn (SDPA on GPU / eager on CPU).
- Qwen3-TTS VoiceDesign (`--engine qwen-syn`): `Qwen3-TTS-12Hz-1.7B-
  VoiceDesign` model dir at `~/.hermes/cache/qwen3-tts-voicedesign/model/`
  (self-contained, 4.3 GB, its own speech_tokenizer — a SEPARATE checkpoint
  from the Base clone model; do NOT point `QWEN3_MODEL` at the wrong one).
  No ref clips. Same `qwen3-tts:local` image (the image's `qwen_tts` module
  exposes both `generate_voice_clone` and `generate_voice_design`). The
  `qwen3-podcast-gpu-target.sh` mounts this dir when `--mode design`.

## Verification (do this)

```bash
ffprobe -v error -show_entries format=duration,bit_rate -of default=nw=1 <out.mp3>
```

- Duration in the expected range (roughly 10-15 s per block).
- Optional: transcribe with faster-whisper (`medium`, cpu int8) and confirm
  no block is missing and no English instruction text leaks. **Whisper is
  unreliable on Spanish** (it often hears English/Chinese) — use it only to
  detect leaks/repetition, never as a quality verdict.

## Pitfalls

- **CosyVoice reference audio is a FILE PATH**, not a tensor: passing a
  resampled tensor makes the model reject it ("Invalid file: tensor(...)").
  If the clip's rate differs from 24 kHz, resample to a temp wav and pass
  that path (the worker does this).
- **Exit 137 from a worker = the 4 GiB cgroup cap, not OMP:** set
  `OMP_NUM_THREADS=4` anyway (the worker does) — it only trims the peak
  (~7.9 GiB → lower); the fix for the cap is `podcast_systemd.sh`
  (MemoryMax=8G) or `--engine piper`. Never synthesize blocks in parallel
  anyway (CPU-bound).
- **Emotion instructions: short ENGLISH + `<|endofprompt|>` only** (the
  `"Speak in a … tone."` / `"Talk …"` pattern; the worker appends
  `<|endofprompt|>` automatically). Long or Spanish instructions bleed into
  the audio; "shouting/screaming" cause repetition.
- **`inference_instruct2` yields single items, not tuples:** iterate
  `for chunk in gen`, never `for _, chunk in`.
- **`CosyVoice3()` takes `load_trt`/`load_vllm`/`fp16`** — there is no
  `load_jit` kwarg (that was CosyVoice2).
- **No CMU phoneme brackets in CosyVoice3** (see English terms section): the
  v3 checkpoint's vocab has no phoneme tokens and wetext corrupts the
  strings; plain English terms are the supported path.
- CosyVoice prints model-download progress to stderr on first load —
  harmless; the worker speaks JSON on stdout only.
- 16 kHz voice models (e.g. `es_ES-mls_9972-low`) sound fast/high-pitched in
  a mixed MP3 — the Piper path resamples every block to 22050 Hz to prevent
  this; keep both voices at the same rate regardless.
- Missing voice B (a legacy "C" is normalized to B) falls back to A with a
  WARNING (the script never crashes on a missing optional voice); missing A is
  a hard ERROR.
- The script text is passed via stdin — never shell-interpolated (Piper: into
  piper; CosyVoice: as JSON lines to the worker).
- `pkill -f "<worker script>"` can match the calling shell and kill it; use
  `pgrep -v` to verify before killing.
- **If one voice sounds quieter than the other, diagnose in two steps:**
  (1) A loudness gap between the two reference clips propagates to the
  output — equalize both refs to the same integrated loudness (−20 LUFS,
  dynamic 2-pass `loudnorm`; a flat `volume=<gain>dB` pass for low-LRA refs;
  never `linear_mode=`, this host's ffmpeg lacks it; compressor first for
  wide-range refs — see the reference-loudness note in the Emotion section)
  and re-synthesize. (2) If the refs are already equal and a gap remains, it
  is engine/voice-dependent (on Qwen3 the male voice stayed ~4 LUFS lower
  with both refs at −20 LUFS) — the current drivers' `assemble()` normalizes
  every block to I=−20 LUFS / TP=−1 dB, which closes it; verify on the
  per-block WAVs (`build/wavs/wavs/` from a GPU run) rather than re-tuning
  refs. Step (1) alone took an earlier CosyVoice A↔C gap from 11.6 dB to
  4.4 dB without touching the model.
- **Qwen3-TTS (`--engine qwen`) has no emotion channel:** `[emotion]` tags
  are dropped silently by the worker (the 1.7B-Base model has no instruction
  mode). Do not expect tone variation; if a podcast needs per-block emotion,
  use the CosyVoice engine. Loudness: keep `refA.wav`/`refB.wav` at −20 LUFS
  in `~/.hermes/cache/qwen3-tts/`, but equalizing the refs alone is NOT
  sufficient — this engine's output level is voice-dependent (with both refs
  at −20 LUFS the male voice still came out ~4 LUFS quieter per block). The
  drivers' `assemble()` closes that residual gap: it normalizes every block
  WAV to I=−20 LUFS / TP=−1 dB before concatenation, so do not chase it by
  re-tuning the reference clips. On an old driver, measure the per-block WAVs
  (a GPU run keeps them at `build/wavs/wavs/`) before touching anything.
  ICL mode also needs the transcripts `refA.txt`/`refB.txt`; without them the
  worker degrades to embedding-only cloning (a `warn` line, still works).
- **Qwen3-TTS worker: the 12 Hz tokenizer does NOT import flash-attn** — only
  the 25 Hz tokenizer does. Use SDPA (GPU) / eager (CPU); there is no
  flash-attn compilation step in the image or the CPU venv. `pip install
  qwen-tts` pulls the FULL package (both tokenizers), so onnxruntime/sox/
  einops are hard deps; torch/torchaudio/numpy must be pinned (constraints)
  so the resolver does not downgrade the CUDA build.
- **Clone vs VoiceDesign are SEPARATE checkpoints (2026-10-25):** the Base
  clone model (7.2 GB) and the VoiceDesign synthetic model (4.3 GB) are
  different weights at different dirs — they do NOT share a single
  `QWEN3_MODEL` mount. The GPU target selects which dir to mount from
  `--mode`; the worker selects which API to call from `QWEN3_MODE`. Getting
  these mixed (e.g. mounting the Base model for a design run) fails at the
  first `generate_voice_design` call.
- **CosyVoice venv `bin/python` symlinks can be stripped (migrated from iaahoy, 2026-10-25):**
  if a CosyVoice CPU run fails in ~30 ms with a bare interpreter error,
  check `~/.hermes/venvs/cosyvoice/bin/` — if the `python`/`python3`/
  `python3.11` symlinks are gone, restore them to the base interpreter named
  in `pyvenv.cfg` (`executable =`), e.g. `ln -sf <base> bin/python3.11 &&
  ln -sf python3.11 bin/python3 && ln -sf python3.11 bin/python`.
- **CPU dtype is fp32, not bf16 (2026-10-21):** bf16 on this i7-12700H was
  4x SLOWER per block (122 s vs 300 s+). CPU fp32 peaks at ~11 GiB RSS on
  short tests, but grows across a full episode: the 2026-11-03 18-block
  clone episode hit 21.6 GiB and OOM-killed a 12G unit at block 3/18 (a
  20G unit completed it, peak 21.6G). Run full CPU episodes in a
  `MemoryMax=32G` systemd unit; 12G is only for short tests; 8 GiB OOMs
  during load.
- **The qwen_tts import prints a "flash-attn is not installed" banner to
  STDOUT (2026-10-21)** — it corrupts the worker's stdout JSON protocol on
  the first read (`JSONDecodeError` in `QwenWorker.__init__`). The worker now
  wraps the whole `import qwen_tts` in `redirect_stdout(devnull)`; any new
  code that spawns this worker must not parse non-JSON lines.

## Keeping this skill in sync with GitHub
This directory is a git repo tracking `jgbarahbot/espanish-podcast`. After any local edit, run `./sync.sh` (commits, fast-forwards, and pushes using `GITHUB_CONTENT_RW_TOKEN` from `~/.hermes/.env` — read it with `grep '^GITHUB_CONTENT_RW_TOKEN=' ~/.hermes/.env | cut -d= -f2- | tr -d '\r'`, never `source .env`, and push as `jgbarahbot`, never `x-access-token`).
