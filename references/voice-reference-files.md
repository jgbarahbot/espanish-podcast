# Voice reference files (refA / refB) — replace and regenerate

The Qwen3-TTS worker clones these WAVs literally: whatever is in the WAV is what is heard in the podcast.

## Locations
- Primary: `~/.hermes/cache/qwen3-tts/ref<LETTER>.wav` + `<LETTER>.txt` (transcription).
- Mirror: `~/.hermes/cache/cosyvoice/ref<LETTER>.wav` — must be MD5-identical to the primary (CosyVoice reads its own copy; always update both).
- refA = user voice (female); refB = male (F0 ~140-150 Hz). Keep the mapping.

## Replacing a reference file (e.g. user uploads a new refB.mp3)
1. Probe source with `ffprobe` (duration, rate) and a loudnorm summary for LRA.
2. Convert to the canonical format (24 kHz / 16-bit / mono) with ffmpeg — run it in the `terminal` tool, not as a blocking Python subprocess inside execute_code (it hangs the kernel).
3. 2-pass loudnorm to I=-20.0 (recipe below); verify a final print shows I ≈ -20.0.
4. Transcribe the final WAV with faster-whisper from `~/tools/diarize-venv` (medium, int8, `-l es`) → save as `ref<LETTER>.txt` (the qwen3tts venv does not have faster-whisper).
5. F0 sanity check (below); back up the old WAV as `ref<LETTER>.wav.bak-HHMM` (HHMM = time of replacement); copy the new WAV to both dirs; verify MD5 match.

## Loudness recipe (target I = -20.0 LUFS)
- 1st pass: `loudnorm=print_format=summary -f null -` to get I, TP, LRA of the source.
- 2nd pass: `loudnorm=I=-20:TP=-1.5:LRA=<measured LRA>:measured_I=...:measured_TP=...:measured_LRA=...` — dynamic mode (linear=false) for LRA ≳ 5, linear mode for low LRA.
- If the 2-pass output settles short of -20.0 (typical with dynamic mode, e.g. lands at -21.9), close the gap with one flat pass: `volume=+<shortfall>dB` to land exactly on -20.0, then re-verify with a print.

## F0 sanity check
- Measure with top-10 autocorrelation plus a Welch spectral peak. Pure autocorrelation can return an octave error (e.g. 89 Hz for a 150 Hz voice); the spectral peak disambiguates.
- A small change vs the previous ref is fine (refB moved 141 → 150 Hz across two recordings); a jump to a different register means the wrong recording.

## Regenerating the episode with the new voice
- Run the GPU swap with BOTH positional args — the script validates them before swapping:
  `systemd-run --user --unit=gpu-swap-qwen3-podcast bash ~/.hermes/gpu-swaps/qwen3-podcast-gpu-swap.sh <editions/YYYY-MM-DD.podcast.txt> <build/podcast.mp3>`
- Missing args → exit 2 (usage error) but the EXIT trap still restores vLLM (safe to retry).
- Stale transient unit after a failed run: `systemctl --user reset-failed gpu-swap-qwen3-podcast`, remove the fragment under `/run/user/1000/systemd/transient/`, `daemon-reload`, then re-run.
- Verify after completion: ffprobe duration; curl the published URL `https://jgbarahbot.github.io/iaahoy/podcast.mp3` and compare its md5 with the local build file (flat path — NOT under editions/). The swap log's block counts show which voices were used (e.g. "9 A / 8 B").

## Per-block loudness normalization (assemble)
- Root cause (measured 2026-12-01): the Qwen3-TTS engine's OUTPUT level is voice-dependent, not reference-level-dependent — even with both refs at -20 LUFS, voice B came out ~4 LUFS quieter than voice A per block. Boosting the reference file does NOT fix it (and a ref near 0 dBFS clips).
- Fix: `assemble()` in both `make_podcast.py` and `qwen3_podcast.py` normalizes every block WAV to I=-20.0 LUFS / TP=-1.0 dBFS before concatenation (blocks already within ±1 LUFS and TP ≤ -1 are left untouched). Flat `volume=<gain>dB` when headroom allows (lossless); 2-pass DYNAMIC loudnorm otherwise. Do NOT use `loudnorm=linear_mode` — it only exists in ffmpeg ≥ 7.0 and this host's build lacks it (filter fails with "Option not found").
- If a block lands 1-2 LUFS short after dynamic mode, that is acceptable; do not chain a third pass.
- Fast re-assembly path: the GPU run keeps per-block WAVs at `build/wavs/wavs/blk_XX.wav` (24 kHz), so you can re-run `assemble()` on existing blocks with a small driver (import the module, call `assemble(wavs, GAP_S, 24000, out_mp3)`) — no TTS re-run, no GPU swap needed — then `publish.py`.

## Renaming/removing a speaker label (e.g. C → B)
- Before regenerating, audit EVERY reference to the old label: SPEAKERS dict, counts dict keys (a leftover `counts["C"]` is a runtime KeyError, not caught at parse time), worker scripts, all GPU swap scripts, episode scripts (sed `^C:` → `B:`), and SKILL.md prose.
- Keep the legacy label parseable (map to the new voice) for backward compatibility with old scripts.
