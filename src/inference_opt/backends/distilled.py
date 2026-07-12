"""Technique 6 — Knowledge distillation (serving the student).

The heaviest but highest-leverage optimization: train a much smaller model
(the *student*) to imitate the big one (the *teacher*). Unlike quantization
or compilation, this changes the architecture itself, so the speedup
compounds with every other technique (you can quantize + compile the student
too).

This backend serves the student produced by ``scripts/distill.py``. Run that
script first; see ``inference_opt/distillation.py`` for the training logic.
"""

from __future__ import annotations

from inference_opt.backends.base import register
from inference_opt.backends.baseline import _TorchBackend
from inference_opt.config import DistillationConfig


@register
class DistilledStudentBackend(_TorchBackend):
    name = "student"
    description = "Distilled student model (~5x fewer params than teacher)"

    def __init__(self, model_id: str | None = None, device: str = "auto"):
        super().__init__(model_id=model_id or "", device=device)

    def _load(self) -> None:
        if not self.model_id:
            student_dir = DistillationConfig().output_dir
            if not (student_dir / "config.json").exists():
                raise FileNotFoundError(
                    f"No student model at {student_dir}. "
                    "Train one first: python scripts/distill.py"
                )
            self.model_id = str(student_dir)
        super()._load()
