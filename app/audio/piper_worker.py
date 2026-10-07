"""Persistent Piper worker; communicate through JSON lines on stdio."""

from __future__ import annotations

import base64
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit("Expected local Piper model and config paths.")

    protocol_stdout = sys.stdout
    try:
        with redirect_stdout(sys.stderr):
            from piper import PiperVoice

            voice = PiperVoice.load(
                Path(sys.argv[1]),
                config_path=Path(sys.argv[2]),
                use_cuda=False,
            )
    except Exception as exc:
        protocol_stdout.write(json.dumps({
            "type": "startup_error",
            "error": f"Piper model load failed ({type(exc).__name__}).",
        }) + "\n")
        protocol_stdout.flush()
        return 1

    for line in sys.stdin:
        try:
            request: dict[str, Any] = json.loads(line)
            with redirect_stdout(sys.stderr):
                from piper.config import SynthesisConfig
                import numpy as np
                import soundfile as sf

                if request.get("warmup"):
                    for _ in voice.synthesize("Hi!"):
                        pass
                    response = {"success": True}
                else:
                    rate = max(-10, min(10, int(request.get("rate", 0))))
                    syn_config = SynthesisConfig(
                        length_scale=1.0 / (1.0 + rate * 0.05),
                        volume=max(0, min(100, int(request.get("volume", 100)))) / 100,
                    )
                    generated = voice.synthesize(
                        str(request["text"]),
                        syn_config=syn_config,
                    )
                    if request.get("stream"):
                        chunk_count = 0
                        for chunk in generated:
                            audio = np.asarray(chunk.audio_float_array, dtype=np.float32)
                            if audio.size == 0:
                                continue
                            protocol_stdout.write(json.dumps({
                                "type": "audio_chunk",
                                "data": base64.b64encode(
                                    audio.astype("<f4", copy=False).tobytes()
                                ).decode("ascii"),
                            }, separators=(",", ":")) + "\n")
                            protocol_stdout.flush()
                            chunk_count += 1
                        if chunk_count == 0:
                            raise RuntimeError("Piper returned no audio frames.")
                        response = {"type": "complete", "success": True}
                    else:
                        chunks = [
                            np.asarray(chunk.audio_float_array, dtype=np.float32)
                            for chunk in generated
                        ]
                        if not chunks:
                            raise RuntimeError("Piper returned no audio frames.")
                        audio = np.concatenate(chunks)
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
                "error": f"Piper synthesis failed ({type(exc).__name__}).",
            }
        protocol_stdout.write(json.dumps(response, separators=(",", ":")) + "\n")
        protocol_stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
