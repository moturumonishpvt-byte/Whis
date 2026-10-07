"""Persistent isolated Kokoro worker; communicate through JSON lines on stdio."""

from __future__ import annotations

import base64
import json
import sys
from contextlib import redirect_stdout
from typing import Any


def main() -> int:
    protocol_stdout = sys.stdout
    pipeline = None
    language = None
    for line in sys.stdin:
        try:
            request: dict[str, Any] = json.loads(line)
            requested_language = str(request["language"])
            with redirect_stdout(sys.stderr):
                if pipeline is None or language != requested_language:
                    from kokoro import KPipeline
                    import torch

                    torch.set_num_threads(4)
                    pipeline = KPipeline(lang_code=requested_language)
                    language = requested_language

                if request.get("warmup"):
                    voice = request.get("voice")
                    if voice:
                        for _ in pipeline("Hi.", voice=str(voice)):
                            pass
                    response = {"success": True}
                    protocol_stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
                    protocol_stdout.flush()
                    continue

                import numpy as np
                import soundfile as sf

                generated = pipeline(
                    str(request["text"]),
                    voice=str(request["voice"]),
                    speed=1.0 + int(request.get("rate", 0)) * 0.05,
                )
                if request.get("stream"):
                    chunk_count = 0
                    volume = int(request.get("volume", 100)) / 100
                    for chunk in generated:
                        audio = np.asarray(chunk[2], dtype=np.float32)
                        if audio.size == 0:
                            continue
                        audio = np.clip(audio * volume, -1.0, 1.0).astype("<f4", copy=False)
                        protocol_stdout.write(json.dumps({
                            "type": "audio_chunk",
                            "data": base64.b64encode(audio.tobytes()).decode("ascii"),
                        }, separators=(",", ":")) + "\n")
                        protocol_stdout.flush()
                        chunk_count += 1
                    if chunk_count == 0:
                        raise RuntimeError("Kokoro returned no audio frames.")
                    response = {"type": "complete", "success": True}
                else:
                    chunks = [
                        np.asarray(chunk[2])
                        for chunk in generated
                    ]
                    if not chunks:
                        raise RuntimeError("Kokoro returned no audio frames.")
                    audio = np.clip(
                        np.concatenate(chunks) * (int(request.get("volume", 100)) / 100),
                        -1.0,
                        1.0,
                    )
                    sf.write(
                        str(request["output_path"]),
                        audio,
                        int(request["sample_rate"]),
                        subtype="PCM_16",
                    )
                    response = {"success": True}
        except Exception as exc:
            response = {
                "type": "complete",
                "success": False,
                "error": f"Kokoro synthesis failed ({type(exc).__name__}).",
            }
        protocol_stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
        protocol_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
