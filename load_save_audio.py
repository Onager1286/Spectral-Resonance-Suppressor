import sys
import numpy as np
import soundfile as sf

def main():
    if len(sys.argv) < 2:
        print("Usage: python load_save_audio.py <input.wav>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = "output.wav"

    info = sf.info(input_path)
    data, sample_rate = sf.read(input_path)

    num_channels = 1 if data.ndim == 1 else data.shape[1]
    num_samples = data.shape[0]
    duration = num_samples / sample_rate

    print(f"Sample rate:  {sample_rate} Hz")
    print(f"Channels:     {num_channels}")
    print(f"Total samples:{num_samples}")
    print(f"Duration:     {duration:.2f} seconds")

    sf.write(output_path, data, sample_rate, subtype=info.subtype)
    print(f"\nSaved to {output_path}")

if __name__ == "__main__":
    main()
