import sys
import numpy as np
import soundfile as sf

FRAME_SIZE = 4096
HOP_SIZE = 1024       # 75% overlap
CUTOFF_FREQ = 5000    # Hz
REDUCTION_DB = -20    # dB

def main():
    if len(sys.argv) < 2:
        print("Usage: python overlap_add.py <input.wav>")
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
    cutoff_bin = np.searchsorted(freqs, CUTOFF_FREQ)
    gain = 10 ** (REDUCTION_DB / 20)

    # Pre-compute window normalization (sum of overlapping windows)
    window_sum = np.zeros(num_samples)
    for pos in range(0, num_samples, HOP_SIZE):
        add_end = min(pos + FRAME_SIZE, num_samples)
        window_sum[pos:add_end] += window[:add_end - pos]
    window_sum = np.maximum(window_sum, 1e-10)  # avoid division by zero

    # Process each channel
    output = np.zeros_like(data)

    for ch in range(num_channels):
        samples = data[:, ch]
        out_channel = np.zeros(num_samples)

        for pos in range(0, num_samples, HOP_SIZE):
            # Extract frame, zero-pad if needed
            end = pos + FRAME_SIZE
            if end <= num_samples:
                frame = samples[pos:end].copy()
            else:
                frame = np.zeros(FRAME_SIZE)
                frame[:num_samples - pos] = samples[pos:]

            # Apply Hann window
            windowed = frame * window

            # FFT -> spectral modification -> IFFT
            spectrum = np.fft.rfft(windowed)
            magnitudes = np.abs(spectrum)
            phases = np.angle(spectrum)
            magnitudes[cutoff_bin:] *= gain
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

    sf.write("output_full.wav", output.astype(np.float32), sample_rate)

    duration = num_samples / sample_rate
    print(f"Duration: {duration:.2f}s | Sample rate: {sample_rate} Hz | Channels: {num_channels}")
    print(f"Frame size: {FRAME_SIZE} | Hop size: {HOP_SIZE} | Cutoff: {CUTOFF_FREQ} Hz | Reduction: {REDUCTION_DB} dB")
    print("Saved output_full.wav")

if __name__ == "__main__":
    main()
