import sys
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

FRAME_SIZE = 4096

def main():
    if len(sys.argv) < 2:
        print("Usage: python fft_analysis.py <input.wav>")
        sys.exit(1)

    input_path = sys.argv[1]

    data, sample_rate = sf.read(input_path)
    samples = data[:, 0] if data.ndim > 1 else data

    mid = len(samples) // 2
    frame = samples[mid - FRAME_SIZE//2 : mid + FRAME_SIZE//2]

    window = np.hanning(FRAME_SIZE)
    frame = frame * window

    spectrum = np.fft.rfft(frame)
    magnitudes = np.abs(spectrum)
    db = 20 * np.log10(magnitudes + 1e-10)
    freqs = np.fft.rfftfreq(FRAME_SIZE, d=1/sample_rate)

    print(f"Frequency bins: {len(freqs)}")
    print(f"Frequency resolution: {freqs[1]:.2f} Hz/bin")

    plt.semilogx(freqs[1:], db[1:])
    plt.xlim(20, sample_rate / 2)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.title("Frequency Spectrum")
    plt.grid(True)
    plt.savefig("spectrum.png")
    print("Saved spectrum to spectrum.png")

if __name__ == "__main__":
    main()
