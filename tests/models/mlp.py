from typing import Sequence

from flax import linen as nn


class MLP(nn.Module):
    input_dim: Sequence[int] = (1, 8)

    @nn.compact
    def __call__(self, x):
        x = nn.Dense(features=8, use_bias=False)(x)
        x = nn.relu(x)
        x = nn.Dense(features=4)(x)
        x = nn.relu(x)
        x = nn.Dense(features=1, use_bias=False)(x)
        return x
