from pathlib import Path


def is_model_dir(d: str) -> bool:
    if not d or not Path(d, "config.json").exists():
        return False
    p = Path(d)
    return (p / "model.safetensors.index.json").exists() or any(p.glob("*.safetensors"))
