"""Check training entry points without importing torch or downloading weights."""
import ast
from pathlib import Path
from app.core.config import settings

def test_training_configuration_fields_exist():
    root = Path(__file__).resolve().parents[1]
    for name in ("train_sft.py", "train_dpo.py"):
        module = ast.parse((root / "training" / name).read_text(encoding="utf-8"))
        attrs = {node.attr for node in ast.walk(module) if isinstance(node, ast.Attribute)
                 and isinstance(node.value, ast.Name) and node.value.id == "Config"}
        assert attrs
        for attr in attrs:
            assert hasattr(settings, attr), f"Training setting missing: {attr}"
