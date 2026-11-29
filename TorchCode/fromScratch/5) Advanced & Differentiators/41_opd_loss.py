import torch
from torch_judge import check
import torch.nn.functional as F

#FOR EACH TOKEN:

# loss = sum_j { w_j * D_KL(pi_theta || pi_teacher_j) }

# where

# D_KL(p || q) = sum_v { p(v) * [log p(v) - log q(v)] }

def opd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, teacher_weights: torch.Tensor | None = None, mask: torch.Tensor | None = None, temperature: float = 1.0) -> torch.Tensor:
  """OPD reverse-KL distillation loss.

  student_logits: (..., V) logits from the student policy
  teacher_logits: (..., V) for one teacher, or (T, ..., V) for T teachers
  teacher_weights: optional (T,) weights, normalized internally
  mask: optional (...) token mask, where 1 = include and 0 = ignore
  temperature: softmax temperature used for distillation
  returns: scalar loss (Tensor)
  """

  if temperature <= 0.0:
      raise ValueError("Temperature can only be positive.")

  if teacher_weights is None: #add dummy first dimension to always have (T, V) shape
     weights = torch.ones((1,))
  else:
    weights = teacher_weights.detach() #(T, )

  if teacher_logits.ndim == student_logits.ndim:
    teacher_logits = teacher_logits.unsqueeze(0) #(T, ..., V) with T = 1 in this case

  T = teacher_logits.shape[0]


  weights = weights / weights.sum() #normalize

  logp_s = torch.log_softmax(student_logits / temperature, dim = -1) #(..., V) meaning (B, V) or (B, S, V)
  logp_t = torch.log_softmax(teacher_logits.detach() / temperature, dim = -1)

  diff = logp_s - logp_t #(T, ..., V)
  kl = torch.sum(torch.exp(logp_s) * diff, dim = -1) #(T, ...)
  weights = weights.reshape((T,) + (1,) * (kl.ndim - 1)) #(T, 1) or (T, 1, 1)

  loss = torch.sum(weights * kl[torch.arange(T), :], dim = 0) * temperature ** 2 #sum over teachers --> (...)

  if mask is None:
    return loss.mean() #mean over all tokens

  return (loss * mask).sum() / mask.sum() #mean over selected tokens


def main():
  check("opd_loss")

if __name__ == "__main__":
  main()