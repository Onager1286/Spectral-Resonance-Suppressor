import sys
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

FRAME_SIZE = 4096
HOP_SIZE = 1024
THRESHOLD_DB = 6.0
MAX_REDUCTION_DB = -18.0
FREQ_SMOOTHING_BINS = 20
ATTACK_SMOOTHING = 0.15
RELEASE_SMOOTHING = 0.6
NOISE_FLOOR_DB = -30.0


def main():
    if len(sys.argv) < 2:
        print("Usage: python dynamic_resonance.py <input.wav>")
        sys.exit(1)

    input_path = sys.argv[1]

    data, sample_rate = sf.read(input_path)

    # Handle mono/stereo uniformly
    if data.ndim == 1:
        data = data.reshape(-1, 1)
        num_channels = 1
    else:
        num_channels = data.shape[1]

    num_samples = data.shape[0]

    # Pre-compute constants
    window = np.hanning(FRAME_SIZE)
    freqs = np.fft.rfftfreq(FRAME_SIZE, d=1/sample_rate)
    num_bins = FRAME_SIZE // 2 + 1

    # Pre-compute window normalization (sum of overlapping windows)
    window_sum = np.zeros(num_samples)
    for pos in range(0, num_samples, HOP_SIZE):
        add_end = min(pos + FRAME_SIZE, num_samples)
        window_sum[pos:add_end] += window[:add_end - pos]
    window_sum = np.maximum(window_sum, 1e-10)

    # Smoothing kernel for local frequency average
    kernel_size = 2 * FREQ_SMOOTHING_BINS + 1
    kernel = np.ones(kernel_size) / kernel_size

    # Process each channel
    output = np.zeros_like(data)

    gain_history = []  # collect per-frame gain arrays (first channel only)

    for ch in range(num_channels):
        samples = data[:, ch]
        out_channel = np.zeros(num_samples)

        # Prime running_avg with first frame to avoid cold-start pop
        first_end = min(FRAME_SIZE, num_samples)
        first_frame = np.zeros(FRAME_SIZE)
        first_frame[:first_end] = samples[:first_end]
        first_windowed = first_frame * window
        first_spectrum = np.fft.rfft(first_windowed)
        first_mag_db = 20 * np.log10(np.abs(first_spectrum) + 1e-10)
        first_local_avg = np.convolve(first_mag_db, kernel, mode='same')
        running_avg = first_mag_db - first_local_avg

        # Prime smoothed_gain so first frame doesn't start with zero reduction
        init_gain_db = np.where(
            running_avg <= THRESHOLD_DB,
            0.0,
            np.maximum(-(running_avg - THRESHOLD_DB), MAX_REDUCTION_DB)
        )
        init_gain_db = np.where(first_mag_db < NOISE_FLOOR_DB, 0.0, init_gain_db)
        smoothed_gain = init_gain_db

        for pos in range(0, num_samples, HOP_SIZE):
            # Extract frame, zero-pad if needed
            end = pos + FRAME_SIZE
            if end <= num_samples:
                frame = samples[pos:end].copy()
            else:
                frame = np.zeros(FRAME_SIZE)
                frame[:num_samples - pos] = samples[pos:]

            # Apply Hann window and FFT
            windowed = frame * window
            spectrum = np.fft.rfft(windowed)

            # Dynamic gain calculation
            mag_db = 20 * np.log10(np.abs(spectrum) + 1e-10)

            # Local frequency average via convolution
            local_avg = np.convolve(mag_db, kernel, mode='same')

            # How much each bin sticks out above local average
            diff = mag_db - local_avg

            # Update running average with attack/release
            alpha = np.where(diff > running_avg, 1 - ATTACK_SMOOTHING, 1 - RELEASE_SMOOTHING)
            running_avg = (1 - alpha) * running_avg + alpha * diff

            # Per-bin gain: suppress bins that exceed threshold
            raw_gain_db = np.where(
                running_avg <= THRESHOLD_DB,
                0.0,
                np.maximum(-(running_avg - THRESHOLD_DB), MAX_REDUCTION_DB)
            )

            # Noise floor gate: skip reduction for quiet bins
            raw_gain_db = np.where(mag_db < NOISE_FLOOR_DB, 0.0, raw_gain_db)

            # Smooth gain envelope with attack/release
            gain_alpha = np.where(raw_gain_db < smoothed_gain, 1 - ATTACK_SMOOTHING, 1 - RELEASE_SMOOTHING)
            smoothed_gain = (1 - gain_alpha) * smoothed_gain + gain_alpha * raw_gain_db

            gain_db = smoothed_gain

            if ch == 0:
                gain_history.append(gain_db.copy())

            # Apply gain
            gain_linear = 10 ** (gain_db / 20)
            magnitudes = np.abs(spectrum) * gain_linear
            phases = np.angle(spectrum)
            modified_spectrum = magnitudes * np.exp(1j * phases)
            modified_frame = np.fft.irfft(modified_spectrum)

            # Overlap-add
            add_end = min(pos + FRAME_SIZE, num_samples)
            out_channel[pos:add_end] += modified_frame[:add_end - pos]

        # Normalize by window sum
        output[:, ch] = out_channel / window_sum

    # Reshape back to 1D for mono
    if num_channels == 1:
        output = output.reshape(-1)

    sf.write("output_dynamic.wav", output.astype(np.float32), sample_rate)

    # Gain plot
    gain_array = np.array(gain_history)  # (num_frames, num_bins)
    num_frames = gain_array.shape[0]
    time_axis = np.arange(num_frames) * HOP_SIZE / sample_rate

    plt.figure(figsize=(10, 6))
    plt.imshow(
        gain_array.T,
        aspect='auto',
        origin='lower',
        extent=[time_axis[0], time_axis[-1], freqs[0], freqs[-1]],
        cmap='viridis'
    )
    plt.colorbar(label="Gain (dB)")
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title("Dynamic Resonance Suppression — Per-Bin Gain")
    plt.tight_layout()
    plt.savefig("gain_plot.png", dpi=150)
    plt.close()

    # Summary
    duration = num_samples / sample_rate
    print(f"Duration: {duration:.2f}s | Sample rate: {sample_rate} Hz | Channels: {num_channels}")
    print(f"Frame size: {FRAME_SIZE} | Hop size: {HOP_SIZE}")
    print(f"Threshold: {THRESHOLD_DB} dB | Max reduction: {MAX_REDUCTION_DB} dB")
    print(f"Freq smoothing: {FREQ_SMOOTHING_BINS} bins | Attack: {ATTACK_SMOOTHING} | Release: {RELEASE_SMOOTHING}")
    print(f"Noise floor: {NOISE_FLOOR_DB} dB")
    print("Saved output_dynamic.wav and gain_plot.png")


if __name__ == "__main__":
    main()
