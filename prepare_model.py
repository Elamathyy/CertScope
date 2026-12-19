"""Reassemble the bundled Vision Transformer model after cloning."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "resources"
EXPECTED = "b6198afa89fecf45172d88141b80bf1a73caa611a73fa4c3aa92d386da155dc0"

def ensure_model():
    target = ROOT / "vit-features.onnx"
    if target.is_file():
        return target
    parts = sorted((ROOT / "model-parts").glob("part-*.bin"))
    if len(parts) != 29:
        raise FileNotFoundError("The 29 bundled model parts are missing.")
    digest = sha256()
    temporary = target.with_suffix(".tmp")
    try:
        with temporary.open("wb") as output:
            for part in parts:
                data = part.read_bytes()
                digest.update(data)
                output.write(data)
        if digest.hexdigest() != EXPECTED:
            raise ValueError("The model parts do not match the expected checksum.")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target

if __name__ == "__main__":
    print(ensure_model())
