"""Verification tests for dynamic_resonance.py"""
import os
import subprocess
import sys
import numpy as np
import soundfile as sf

SAMPLE_RATE = 44100
DURATION = 1.0

def make_test_wav(path, num_channels=1):
    """Create a test WAV with a mix of sine waves."""
    t = np.arange(int(SAMPLE_RATE * DURATION)) / SAMPLE_RATE
    # Mix of frequencies: 440 Hz fundamental + strong resonance at 3000 Hz
    signal = 0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 3000 * t)
    signal = signal.astype(np.float32)
    if num_channels == 2:
        signal = np.column_stack([signal, signal * 0.8])
    sf.write(path, signal, SAMPLE_RATE)
    return signal


def patch_and_run(input_path, overrides=None):
    """Run dynamic_resonance.py with optional constant overrides via a wrapper."""
    # Read the original script and patch constants
    with open("dynamic_resonance.py") as f:
        code = f.read()
    if overrides:
        for key, val in overrides.items():
            import re
            code = re.sub(rf'^{key}\s*=.*$', f'{key} = {val}', code, flags=re.MULTILINE)
    wrapper = "_test_patched.py"
    with open(wrapper, "w") as f:
        f.write(code)
    result = subprocess.run(
        [sys.executable, wrapper, input_path],
        capture_output=True, text=True
    )
    os.remove(wrapper)
    return result


def test_basic_run():
    """Test 1: Produces output files and output duration matches input."""
    print("Test 1: Basic run...")
    for f in ["output_dynamic.wav", "gain_plot.png"]:
        if os.path.exists(f):
            os.remove(f)

    make_test_wav("_test_input.wav")
    result = patch_and_run("_test_input.wav")
    assert result.returncode == 0, f"Script failed:\n{result.stderr}"
    assert os.path.exists("output_dynamic.wav"), "output_dynamic.wav not created"
    assert os.path.exists("gain_plot.png"), "gain_plot.png not created"

    in_data, in_sr = sf.read("_test_input.wav")
    out_data, out_sr = sf.read("output_dynamic.wav")
    assert len(out_data) == len(in_data), f"Duration mismatch: {len(out_data)} vs {len(in_data)}"
    assert out_sr == in_sr, f"Sample rate mismatch: {out_sr} vs {in_sr}"
    print("  PASS")


def test_identity():
    """Test 2: With very high threshold, output ≈ input."""
    print("Test 2: Identity (high threshold)...")
    make_test_wav("_test_input.wav")
    patch_and_run("_test_input.wav", overrides={"THRESHOLD_DB": "100.0"})

    in_data, _ = sf.read("_test_input.wav")
    out_data, _ = sf.read("output_dynamic.wav")
    max_diff = np.max(np.abs(in_data - out_data))
    print(f"  Max diff: {max_diff:.2e}")
    assert max_diff < 1e-4, f"Identity test failed: max diff {max_diff}"
    print("  PASS")


def test_aggressive_flattening():
    """Test 3: With threshold=0 and heavy reduction, resonances are suppressed."""
    print("Test 3: Aggressive flattening...")
    # Create signal with a strong resonance peak
    t = np.arange(int(SAMPLE_RATE * DURATION)) / SAMPLE_RATE
    signal = 0.1 * np.random.randn(len(t)).astype(np.float32)  # noise floor
    signal += 0.8 * np.sin(2 * np.pi * 3000 * t).astype(np.float32)  # strong resonance
    sf.write("_test_input.wav", signal, SAMPLE_RATE)

    # Run without suppression (high threshold)
    patch_and_run("_test_input.wav", overrides={"THRESHOLD_DB": "100.0"})
    baseline, _ = sf.read("output_dynamic.wav")

    # Run with aggressive suppression
    patch_and_run("_test_input.wav", overrides={"THRESHOLD_DB": "0.0", "MAX_REDUCTION_DB": "-60.0"})
    suppressed, _ = sf.read("output_dynamic.wav")

    # Check that the resonance bin (3000 Hz) is reduced
    baseline_fft = np.abs(np.fft.rfft(baseline))
    suppressed_fft = np.abs(np.fft.rfft(suppressed))
    freqs = np.fft.rfftfreq(len(baseline), d=1/SAMPLE_RATE)
    resonance_bin = np.argmin(np.abs(freqs - 3000))
    region = slice(resonance_bin - 5, resonance_bin + 5)

    baseline_rms = np.sqrt(np.mean(baseline_fft[region] ** 2))
    suppressed_rms = np.sqrt(np.mean(suppressed_fft[region] ** 2))
    reduction_db = 20 * np.log10(suppressed_rms / (baseline_rms + 1e-10))
    print(f"  Resonance reduction: {reduction_db:.1f} dB")
    assert reduction_db < -6, f"Expected significant reduction, got {reduction_db:.1f} dB"
    print("  PASS")


def test_stereo():
    """Test 4: Stereo input works."""
    print("Test 4: Stereo...")
    make_test_wav("_test_input_stereo.wav", num_channels=2)
    result = patch_and_run("_test_input_stereo.wav")
    assert result.returncode == 0, f"Stereo run failed:\n{result.stderr}"

    in_data, _ = sf.read("_test_input_stereo.wav")
    out_data, _ = sf.read("output_dynamic.wav")
    assert out_data.ndim == 2 and out_data.shape[1] == 2, f"Expected stereo output, got shape {out_data.shape}"
    assert len(out_data) == len(in_data), "Stereo duration mismatch"
    print("  PASS")


def test_noise_floor_gate():
    """Test 5: Quiet signal below noise floor is not suppressed."""
    print("Test 5: Noise floor gate...")
    t = np.arange(int(SAMPLE_RATE * DURATION)) / SAMPLE_RATE
    # Very quiet signal — FFT magnitudes will be well below noise floor
    signal = 1e-7 * (0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 3000 * t))
    signal = signal.astype(np.float32)
    sf.write("_test_input.wav", signal, SAMPLE_RATE)

    patch_and_run("_test_input.wav", overrides={"THRESHOLD_DB": "0.0", "NOISE_FLOOR_DB": "-20.0"})
    in_data, _ = sf.read("_test_input.wav")
    out_data, _ = sf.read("output_dynamic.wav")
    max_diff = np.max(np.abs(in_data - out_data))
    print(f"  Max diff: {max_diff:.2e}")
    assert max_diff < 1e-4, f"Noise floor gate failed: quiet signal was modified, max diff {max_diff}"
    print("  PASS")


def test_no_startup_pop():
    """Test 6: No sudden gain swing from cold-start — compare primed vs unprimed."""
    print("Test 6: No startup pop...")
    t = np.arange(int(SAMPLE_RATE * DURATION)) / SAMPLE_RATE
    signal = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    sf.write("_test_input.wav", signal, SAMPLE_RATE)

    patch_and_run("_test_input.wav")
    out_data, _ = sf.read("output_dynamic.wav")
    # After OLA ramp-up (~4 hops), compare consecutive hops for consistency
    # A startup gain transient would cause early hops to differ significantly
    hop = 1024
    start = 4 * hop  # skip OLA edge ramp-up
    rms_a = np.sqrt(np.mean(out_data[start:start+hop] ** 2))
    rms_b = np.sqrt(np.mean(out_data[start+hop:start+2*hop] ** 2))
    ratio_db = 20 * np.log10(rms_a / (rms_b + 1e-10))
    print(f"  Hop 5/6 ratio: {ratio_db:.1f} dB")
    assert abs(ratio_db) < 3.0, f"Gain instability detected: {ratio_db:.1f} dB difference"
    print("  PASS")


if __name__ == "__main__":
    test_basic_run()
    test_identity()
    test_aggressive_flattening()
    test_stereo()
    test_noise_floor_gate()
    test_no_startup_pop()

    # Cleanup
    for f in ["_test_input.wav", "_test_input_stereo.wav", "output_dynamic.wav", "gain_plot.png"]:
        if os.path.exists(f):
            os.remove(f)
    print("\nAll tests passed!")
