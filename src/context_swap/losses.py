import torch
from torch.nn import functional as F


def nt_xent_loss(
    first: torch.Tensor,
    second: torch.Tensor,
    temperature: float = 0.5,
) -> torch.Tensor:
    """Compute SimCLR's normalized temperature-scaled cross-entropy loss."""
    if first.shape != second.shape or first.ndim != 2:
        raise ValueError("SimCLR embeddings must be two tensors with the same [batch, features] shape.")
    if first.shape[0] < 2:
        raise ValueError("SimCLR needs at least two positive pairs in each batch.")
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")

    batch_size = first.shape[0]
    embeddings = F.normalize(torch.cat((first, second), dim=0), dim=1)
    similarities = embeddings @ embeddings.T / temperature
    diagonal = torch.eye(2 * batch_size, dtype=torch.bool, device=embeddings.device)
    similarities = similarities.masked_fill(diagonal, float("-inf"))
    targets = (torch.arange(2 * batch_size, device=embeddings.device) + batch_size) % (
        2 * batch_size
    )
    return F.cross_entropy(similarities, targets)
