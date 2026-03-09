# Spectral Resonance Suppressor

## Project Overview
Audio DSP tool that loads WAV files, analyzes their frequency content via FFT, and applies spectral modifications (high-frequency suppression above a configurable cutoff).

## Tech Stack
- Python 3 with virtual environment (`venv/`)
- **numpy** — FFT and array operations
- **soundfile** — WAV I/O
- **matplotlib** — spectrum visualization

## Project Structure
- `load_save_audio.py` — Audio I/O pipeline: reads WAV, prints metadata, writes copy
- `fft_analysis.py` — FFT analysis of a single frame, outputs `spectrum.png`
- `spectral_modification.py` — Applies dB reduction above a cutoff frequency, outputs `before.wav`, `after.wav`, and `comparison.png`
- `overlap_add.py` — Full-file overlap-add processing with 75% overlap Hann windows, outputs `output_full.wav`
- `dynamic_resonance.py` — Dynamic per-bin resonance suppression using frequency and time smoothing, outputs `output_dynamic.wav` and `gain_plot.png`

## Key Constants
- `FRAME_SIZE = 4096` — FFT window size (used in analysis and modification)
- `CUTOFF_FREQ = 5000` Hz — frequency above which suppression is applied
- `REDUCTION_DB = -20` dB — gain reduction above cutoff
- `HOP_SIZE = 1024` — overlap-add hop (75% overlap with `FRAME_SIZE = 4096`)
- `THRESHOLD_DB = 6.0` — dB above local average before suppression kicks in (dynamic mode)
- `MAX_REDUCTION_DB = -18.0` — maximum per-bin gain reduction (dynamic mode)
- `FREQ_SMOOTHING_BINS = 20` — half-width of frequency smoothing kernel (dynamic mode)
- `ATTACK_SMOOTHING = 0.15` — smoothing coefficient for gain reduction onset; lower = slower attack (dynamic mode)
- `RELEASE_SMOOTHING = 0.6` — smoothing coefficient for gain reduction release; higher = faster release (dynamic mode)
- `NOISE_FLOOR_DB = -30.0` — absolute magnitude threshold below which no suppression is applied (dynamic mode)

## Running Scripts
All scripts take an input WAV file as the first CLI argument:
```
python load_save_audio.py input.wav
python fft_analysis.py input.wav
python spectral_modification.py input.wav
python overlap_add.py input.wav
python dynamic_resonance.py input.wav
```
Activate the venv first: `source venv/bin/activate`

## Conventions
- Scripts use `sys.argv` for CLI args with usage messages on missing input
- Mono processing: multi-channel audio is reduced to first channel for analysis
- Hanning window applied before FFT
- Generated artifacts (`.wav`, `.png`) are gitignored

## Branch Strategy
- `main` — stable, merged code
- Feature branches follow `ticket-N-description` naming
