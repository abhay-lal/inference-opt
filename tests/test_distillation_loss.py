import torch

from inference_opt.distillation import distillation_loss


def test_loss_is_zero_ish_when_student_matches_teacher():
    logits = torch.tensor([[2.0, -1.0], [-0.5, 1.5]])
    labels = logits.argmax(dim=-1)
    loss = distillation_loss(logits, logits, labels, temperature=2.0, alpha=1.0)
    assert loss.item() < 1e-6  # KL(p || p) == 0


def test_loss_decreases_as_student_approaches_teacher():
    teacher = torch.tensor([[3.0, -3.0]])
    labels = teacher.argmax(dim=-1)
    far = torch.tensor([[-3.0, 3.0]])
    near = torch.tensor([[2.0, -2.0]])
    loss_far = distillation_loss(far, teacher, labels, temperature=2.0, alpha=0.7)
    loss_near = distillation_loss(near, teacher, labels, temperature=2.0, alpha=0.7)
    assert loss_near < loss_far


def test_alpha_zero_ignores_teacher():
    teacher = torch.tensor([[5.0, -5.0]])
    student = torch.tensor([[1.0, 0.0]])
    labels = torch.tensor([0])
    loss = distillation_loss(student, teacher, labels, temperature=2.0, alpha=0.0)
    expected = torch.nn.functional.cross_entropy(student, labels)
    assert torch.isclose(loss, expected)
