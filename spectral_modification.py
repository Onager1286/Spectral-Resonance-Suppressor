import sys
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

FRAME_SIZE = 4096
CUTOFF_FREQ = 5000   # Hz — bins above this get reduced
REDUCTION_DB = -20   # dB reduction applied to those bins

def main():
    if len(sys.argv) < 2:
        print("Usage: python spectral_modification.py <input.wav>")
        sys.exit(1)

    input_path = sys.argv[1]

    data, sample_rate = sf.read(input_path)
    samples = data[:, 0] if data.ndim > 1 else data

    mid = len(samples) // 2
    frame = samples[mid - FRAME_SIZE//2 : mid + FRAME_SIZE//2]

    window = np.hanning(FRAME_SIZE)
    windowed = frame * window

    spectrum = np.fft.rfft(windowed)
    freqs = np.fft.rfftfreq(FRAME_SIZE, d=1/sample_rate)
    db_before = 20 * np.log10(np.abs(spectrum) + 1e-10)

    gain = 10 ** (REDUCTION_DB / 20)
    magnitudes = np.abs(spectrum)
    phases = np.angle(spectrum)
    cutoff_bin = np.searchsorted(freqs, CUTOFF_FREQ)
    magnitudes[cutoff_bin:] *= gain
    modified_spectrum = magnitudes * np.exp(1j * phases)

    db_after = 20 * np.log10(magnitudes + 1e-10)

    modified_frame = np.fft.irfft(modified_spectrum)

    sf.write("before.wav", frame.astype(np.float32), sample_rate)
    sf.write("after.wav", modified_frame.astype(np.float32), sample_rate)

    plt.semilogx(freqs[1:], db_before[1:], color='blue', label='Before')
    plt.semilogx(freqs[1:], db_after[1:], color='red', label='After')
    plt.xlim(20, sample_rate / 2)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.title("Spectral Modification")
    plt.legend()
    plt.grid(True)
    plt.savefig("comparison.png")

    print(f"Cutoff frequency: {CUTOFF_FREQ} Hz (bin {cutoff_bin})")
    print(f"Reduction: {REDUCTION_DB} dB above cutoff")
    print("Saved before.wav")
    print("Saved after.wav")
    print("Saved comparison.png")

if __name__ == "__main__":
    main()
