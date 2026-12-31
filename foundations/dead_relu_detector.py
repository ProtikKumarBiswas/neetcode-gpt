import torch
import torch.nn as nn
from typing import List


class Solution:

    def detect_dead_neurons(self, model: nn.Module, x: torch.Tensor) -> List[float]:
        # Forward pass through the model.
        # After each ReLU layer, compute the fraction of neurons that are dead.
        # A neuron is dead if it outputs 0 for ALL samples in the batch.
        # Return a list of dead fractions (one per ReLU layer), rounded to 4 decimals.
        with torch.no_grad():
            x_i = x.clone()
            stats = []
            for layer in model:
                x_i = layer(x_i)
                if isinstance(layer, nn.ReLU):
                    stats.append(round((x_i <= 0).all(dim=0).float().mean().item(), 4))
            return stats
                    


    def strictly_increasing(self, stats: List) -> bool:
        prev_val = stats[0]
        for i in stats[1:]:
            if i < prev_val:
                return False
            prev_val = i
        return True



    def suggest_fix(self, dead_fractions: List[float]) -> str:
        # Given dead fractions per ReLU layer, suggest a fix.
        # Check in this order:
        # 1. 'use_leaky_relu' if any layer has dead fraction > 0.5
        # 2. 'reinitialize' if the first layer has dead fraction > 0.3
        # 3. 'reduce_learning_rate' if dead fraction strictly increases
        #    with depth AND the last layer's fraction > 0.1
        # 4. 'healthy' if max dead fraction < 0.1
        # 5. 'healthy' otherwise

        g_check = lambda l, val: any(i>val for i in l)

        if  g_check(dead_fractions, 0.5):
            return "use_leaky_relu"
        elif dead_fractions[0] > 0.3:
            return "reinitialize"
        elif self.strictly_increasing(dead_fractions) and dead_fractions[-1] > 0.1:
            return "reduce_learning_rate"
        elif max(dead_fractions) < 0.1:
            return "healthy"
        else:
            return "healthy"