import torch
from torch_judge import check
import torch.nn.functional as F

def ppo_loss(new_logps: torch.Tensor, old_logps: torch.Tensor, advantages: torch.Tensor, clip_ratio: float = 0.2) -> torch.Tensor:
  """PPO clipped surrogate loss over a batch."""
  old_logps = old_logps.detach()
  advantages = advantages.detach()

  unclipped = torch.exp(new_logps - old_logps)
  clipped = torch.clamp(unclipped, 1 - clip_ratio, 1 + clip_ratio)

  loss = - torch.minimum(advantages * unclipped, advantages * clipped)
  return loss.mean()


def main():
  check("ppo_loss")

if __name__ == "__main__":
  main()