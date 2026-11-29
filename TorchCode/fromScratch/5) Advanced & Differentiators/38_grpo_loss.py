import torch
from torch_judge import check
import torch.nn.functional as F

def grpo_loss(logps: torch.Tensor, rewards: torch.Tensor, group_ids: torch.Tensor,
              eps: float = 1e-5) -> torch.Tensor:
    """GRPO loss over a batch.

    logps: (B,) policy log-probs for each sampled response
    rewards: (B,) scalar rewards for each response
    group_ids: (B,) integers, same id = same prompt/group
    returns: scalar loss (Tensor)
    """

    groups = group_ids.unique()
    n_groups = len(groups)

    loss_tot = torch.zeros(())

    for g in groups:
       mask = group_ids == g
       r = rewards[mask]
       logp = logps[mask]
       r_mean = torch.mean(r)
       r_std = torch.std(r, unbiased=False)
       a = ((r - r_mean) / (r_std + eps)).detach() #no grads
       loss = (- a * logp).mean()
       loss_tot += loss

    return loss_tot / n_groups

def main():
  check("grpo_loss")

if __name__ == "__main__":
  main()