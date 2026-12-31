import torch
import torch.nn as nn
from torchtyping import TensorType

class Solution(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        # Architecture: Linear(784, 512) -> ReLU -> Dropout(0.2) -> Linear(512, 10) -> Sigmoid
        self.model = nn.Sequential()
        self.model.add_module("linear1", nn.Linear(784, 512))
        self.model.add_module("relu", nn.ReLU())
        self.model.add_module("dropout", nn.Dropout(0.2))
        self.model.add_module("linear2", nn.Linear(512, 10))
        self.model.add_module("sigmoid", nn.Sigmoid())

    def forward(self, images: TensorType[float]) -> TensorType[float]:
        torch.manual_seed(0)
        # images shape: (batch_size, 784)
        # Return the model's prediction to 4 decimal places

        flat_img = images.flatten(start_dim=1)
        y = self.model(images)
        return torch.round(y * 10000) / 10000
