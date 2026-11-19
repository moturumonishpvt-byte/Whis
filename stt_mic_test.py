import sounddevice as sd
import numpy as np
import wave
import time
from pathlib import Path

DEVICE = 1
ROOT = Path("stt_diagnostics")
ROOT.mkdir(exist_ok=True)

PHRASE = "Give me a longer explanation of binary search."

def save_wav(path, audio, samplerate):
    audio_i16 = np.clip(audio, -1.0, 1.0)
    audio_i16 = (audio_i16 * 32767).astype(np.int16)

    channels = 1 if audio_i16.ndim == 1 else audio_i16.shape[1]

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(audio_i16.tobytes())

def rms(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0

def analyze(audio, samplerate, name):
    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    print("Shape:", audio.shape)
    print("Sample rate:", samplerate)
    print("Duration:", round(len(audio) / samplerate, 3), "s")

    bg = audio[:int(2 * samplerate)]
    speech = audio[int(2 * samplerate):int(7 * samplerate)]
    tail = audio[int(7 * samplerate):int(9 * samplerate)]

    if audio.ndim == 1:
        channels = [audio]
    else:
        channels = [audio[:, i] for i in range(audio.shape[1])]

    for i, channel in enumerate(channels, 1):
        bg_ch = channel[:int(2 * samplerate)]
        speech_ch = channel[int(2 * samplerate):int(7 * samplerate)]
        tail_ch = channel[int(7 * samplerate):int(9 * samplerate)]

        speech_rms = rms(speech_ch)
        bg_rms = rms(bg_ch)
        peak = float(np.max(np.abs(speech_ch))) if speech_ch.size else 0.0
        clipping = float(np.mean(np.abs(speech_ch) >= 0.999) * 100)

        print(f"Channel {i}:")
        print(f"  Background RMS : {bg_rms:.6f}")
        print(f"  Speech RMS     : {speech_rms:.6f}")
        print(f"  Speech peak    : {peak:.6f}")
        print(f"  Tail RMS       : {rms(tail_ch):.6f}")
        print(f"  Speech/noise   : {speech_rms / max(bg_rms, 1e-9):.2f}x")
        print(f"  Clipping       : {clipping:.4f}%")

def capture(label, samplerate, channels, filename):
    print()
    print("#" * 70)
    print(label)
    print(f"{samplerate} Hz / {channels} channel(s)")
    print("#" * 70)

    print("Starting in 3...")
    time.sleep(1)
    print("2...")
    time.sleep(1)
    print("1...")
    time.sleep(1)

    frames = []

    def callback(indata, frame_count, time_info, status):
        if status:
            print("AUDIO STATUS:", status, flush=True)
        frames.append(indata.copy())

    print("SILENCE — 2 seconds")
    with sd.InputStream(
        samplerate=samplerate,
        channels=channels,
        dtype="float32",
        device=DEVICE,
        blocksize=1024,
        callback=callback
    ):
        time.sleep(2)

        print('>>> SPEAK NOW:')
        print(f'>>> "{PHRASE}"')

        time.sleep(5)

        print(">>> STOP SPEAKING")
        time.sleep(2)

    audio = np.concatenate(frames, axis=0)

    if channels == 1:
        audio = audio[:, 0]

    path = ROOT / filename
    save_wav(path, audio, samplerate)

    analyze(audio, samplerate, label)

    print("Saved:", path)
    return audio

print()
print("WHIS MICROPHONE DIAGNOSTIC")
print("Device: 1 — Microphone Array (Realtek(R) Audio)")
print()
print("During EACH test:")
print("  2 sec silence")
print("  5 sec: say the sentence ONCE")
print("  2 sec silence")
print()
print("Do not repeat the sentence.")
input("Press ENTER to start the native 44.1 kHz stereo test...")

capture(
    "NATIVE MICROPHONE TEST",
    44100,
    2,
    "mic_native_44k_stereo.wav"
)

input("\nPress ENTER to start the WHIS 16 kHz mono test...")

capture(
    "WHIS FORMAT TEST",
    16000,
    1,
    "mic_whis_16k_mono.wav"
)

print()
print("=" * 70)
print("DONE")
print("=" * 70)

for p in sorted(ROOT.glob("*.wav")):
    print(f"{p.name}: {p.stat().st_size:,} bytes")
