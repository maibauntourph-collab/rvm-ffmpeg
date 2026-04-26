"""Integration test for the TorchScript matting backend.

Skipped automatically if torch is not installed or no RVM checkpoint is
present in ./models. When run, it loads the real model, processes a few
synthetic frames, and asserts the alpha matte has the expected shape and
range.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

MODELS_DIR = os.path.join(ROOT, "models")


def _find_model() -> str | None:
    if not os.path.isdir(MODELS_DIR):
        return None
    for name in sorted(os.listdir(MODELS_DIR)):
        if name.endswith(".torchscript"):
            return os.path.join(MODELS_DIR, name)
    return None


_TORCH_AVAILABLE = True
try:
    import torch  # noqa: F401
except ImportError:
    _TORCH_AVAILABLE = False

_MODEL_PATH = _find_model()


@unittest.skipUnless(_TORCH_AVAILABLE, "torch not installed")
@unittest.skipUnless(_MODEL_PATH, "no RVM .torchscript checkpoint in ./models")
class TorchScriptBackendIntegrationTest(unittest.TestCase):
    def test_backend_is_torchscript_and_alpha_is_valid(self):
        from rvm_pipeline.matting.rvm_engine import MattingConfig, MattingEngine

        engine = MattingEngine(MattingConfig(model_path=_MODEL_PATH, device="cpu"))
        self.assertEqual(engine.backend_name, "torchscript")

        rng = np.random.default_rng(0)
        for _ in range(3):
            frame = rng.integers(0, 256, (180, 320, 3), dtype=np.uint8)
            fgr, alpha = engine.process(frame)
            self.assertEqual(fgr.shape, (180, 320, 3))
            self.assertEqual(alpha.shape, (180, 320))
            self.assertGreaterEqual(alpha.min(), 0.0)
            self.assertLessEqual(alpha.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
