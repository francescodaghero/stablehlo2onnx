from typing import Sequence

from flax import linen as nn


class CNN(nn.Module):
    input_dim: Sequence[int] = (1, 8, 8, 3)

    @nn.compact
    def __call__(self, x):
        x = nn.Conv(features=4, kernel_size=(3, 3), use_bias=False, padding=1)(x)
        x = nn.relu(x)
        x = nn.Conv(features=8, kernel_size=(3, 3), use_bias=False, strides=1)(x)
        x = nn.relu(x)
        # x = nn.avg_pool(x, window_shape=(2, 2), strides=(2, 2), padding="SAME")
        x = x.reshape((x.shape[0], -1))  # Flatten
        x = nn.Dense(features=4, use_bias=False)(x)
        x = nn.relu(x)
        x = nn.Dense(features=1, use_bias=False)(x)
        return x
