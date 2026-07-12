"""Knowledge distillation: train a small student to mimic the big teacher.

The core idea (Hinton et al., 2015): the teacher's full probability
distribution ("soft labels") carries more signal than the argmax label —
it encodes *how confident* the teacher is and which classes it considers
similar. The student is trained on a weighted mix of:

- **KL divergence** between temperature-softened student and teacher
  distributions (the distillation loss), and
- **cross-entropy** against hard labels (here: the teacher's argmax, since
  our transfer corpus is unlabeled).

Temperature > 1 flattens both distributions so small logit differences —
the "dark knowledge" — contribute to the gradient. The KL term is scaled by
T^2 to keep gradient magnitudes comparable across temperatures.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from inference_opt.config import (
    DistillationConfig,
    STUDENT_MODEL_ID,
    TEACHER_MODEL_ID,
    resolve_device,
)
from inference_opt.data import generate_reviews
from inference_opt.modeling import load_model, load_tokenizer


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    hard_labels: torch.Tensor,
    temperature: float,
    alpha: float,
) -> torch.Tensor:
    soft_student = F.log_softmax(student_logits / temperature, dim=-1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=-1)
    kl = F.kl_div(soft_student, soft_teacher, reduction="batchmean") * temperature**2
    ce = F.cross_entropy(student_logits, hard_labels)
    return alpha * kl + (1 - alpha) * ce


@torch.inference_mode()
def _teacher_logits(
    texts: list[str], config: DistillationConfig, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute teacher soft labels for the whole transfer set once.

    Precomputing (instead of running the teacher inside the training loop)
    is itself an inference optimization: the teacher runs in large batches,
    once, and training only pays for the student.
    """
    tokenizer = load_tokenizer(TEACHER_MODEL_ID)
    teacher = load_model(TEACHER_MODEL_ID, device=device)

    encoded = tokenizer(
        texts, padding="max_length", truncation=True,
        max_length=config.sequence_length, return_tensors="pt",
    )
    all_logits = []
    for start in range(0, len(texts), 64):
        batch = {k: v[start : start + 64].to(device) for k, v in encoded.items()}
        all_logits.append(teacher(**batch).logits.cpu())
    logits = torch.cat(all_logits)
    return encoded["input_ids"], encoded["attention_mask"], logits


def train_student(config: DistillationConfig | None = None) -> str:
    """Distill the teacher into a student; returns the output directory."""
    config = config or DistillationConfig()
    device = resolve_device()
    print(f"Device: {device}")

    texts = generate_reviews(config.max_train_samples, seed=123)
    print(f"Computing teacher soft labels for {len(texts)} transfer examples...")
    input_ids, attention_mask, teacher_logits = _teacher_logits(texts, config, device)
    hard_labels = teacher_logits.argmax(dim=-1)

    # Student tokenizer must match the student vocab. BERT-Tiny shares the
    # bert-base-uncased vocab with DistilBERT, so token IDs are compatible;
    # we still save the student's own tokenizer with the model artifact.
    student = load_model(STUDENT_MODEL_ID, device=device)
    student.train()

    dataset = TensorDataset(input_ids, attention_mask, teacher_logits, hard_labels)
    loader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(student.parameters(), lr=config.learning_rate)

    for epoch in range(config.epochs):
        total, correct, running_loss = 0, 0, 0.0
        for ids, mask, t_logits, labels in loader:
            ids, mask = ids.to(device), mask.to(device)
            t_logits, labels = t_logits.to(device), labels.to(device)

            s_logits = student(input_ids=ids, attention_mask=mask).logits
            loss = distillation_loss(
                s_logits, t_logits, labels, config.temperature, config.alpha
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(ids)
            correct += (s_logits.argmax(-1) == labels).sum().item()
            total += len(ids)
        print(
            f"epoch {epoch + 1}/{config.epochs} "
            f"loss={running_loss / total:.4f} "
            f"agreement-with-teacher={correct / total:.1%}"
        )

    student.eval()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(config.output_dir)
    load_tokenizer(STUDENT_MODEL_ID).save_pretrained(config.output_dir)
    print(f"Student saved to {config.output_dir}")
    return str(config.output_dir)
