from flax import nnx
from functools import partial

class MnistCNN(nnx.Module):
    def __init__(self, rngs: nnx.Rngs):
        self.conv1 = nnx.Conv(in_features=1, out_features=32, kernel_size=(3, 3), rngs=rngs)
        self.conv2 = nnx.Conv(in_features=32, out_features=64, kernel_size=(3, 3), rngs=rngs)
        self.avg_pool = partial(nnx.avg_pool, window_shape=(2, 2), strides=(2, 2))
        self.batch_norm1 = nnx.BatchNorm(num_features=32, rngs=rngs)
        self.batch_norm2 = nnx.BatchNorm(num_features=64, rngs=rngs)
        self.dropout = nnx.Dropout(rate=0.3,rngs=rngs)
        self.linear1 = nnx.Linear(3136, 512, rngs=rngs)
        self.linear2 = nnx.Linear(512, 256, rngs=rngs)
        self.linear3 = nnx.Linear(256, 10, rngs=rngs)

    def __call__(self, x):
        # First Conv Layer
        x = self.conv1(x)
        x = self.batch_norm1(x)
        x = nnx.relu(x)
        x = self.avg_pool(x)

        # Second Conv Layer
        x = self.conv2(x)
        x = self.batch_norm2(x)
        x = nnx.relu(x)
        x = self.avg_pool(x)

        # Flatten
        x = x.reshape(x.shape[0], -1)

        # Dense layer
        x = nnx.relu(self.dropout(self.linear1(x)))
        x = nnx.relu(self.dropout(self.linear2(x)))
        x = self.linear3(x)
        return x