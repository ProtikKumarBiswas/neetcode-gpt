import torch
import torch.nn as nn
from typing import List, Dict


class Solution:

    def dict_round(self, d: Dict[str, float]) -> Dict[str, float]:
        for i in d:
            d[i] = round(d[i], 4)
        return d

    def compute_activation_stats(self, model: nn.Module, x: torch.Tensor) -> List[Dict[str, float]]:
        # Forward pass through model layer by layer
        # After each nn.Linear, record: mean, std, dead_fraction
        # Run with torch.no_grad(). Round to 4 decimals.

        with torch.no_grad():
            stats = []
            for layer in model:
                x = layer(x)
                if isinstance(layer, nn.Linear):
                    stats.append(self.dict_round({
                        "mean": x.mean().item(),
                        "std": x.std().item(),
                        "dead_fraction": (x <= 0).all(dim=0).float().mean().item()
                    }))
        return stats

        

    def compute_gradient_stats(self, model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> List[Dict[str, float]]:
        # Forward + backward pass with nn.MSELoss
        # For each nn.Linear layer's weight gradient, record: mean, std, norm
        # Call model.zero_grad() first. Round to 4 decimals.
        
        model.zero_grad()
        stats = []
        
        # Forward propagation
        y_bar = model(x)
        mse = nn.MSELoss()
        loss = mse(y_bar, y)

        # Backpropagation
        loss.backward()

        # Caculate the stats
        for layer in model:
            if isinstance(layer, nn.Linear) and layer.weight.grad is not None:
                grad = layer.weight.grad
                stats.append(self.dict_round({
                            "mean": grad.mean().item(),
                            "std": grad.std().item(),
                            "norm": grad.norm().item()
                        }))
        return stats





    def diagnose(self, activation_stats: List[Dict[str, float]], gradient_stats: List[Dict[str, float]]) -> str:
        # Classify network health based on the stats
        # Return: 'dead_neurons', 'exploding_gradients', 'vanishing_gradients', or 'healthy'
        # Check in priority order (see problem description for thresholds)

        check_g_condition = lambda stat_list, key, value: any(stats[key] > value for stats in stat_list)
        check_l_condition = lambda stat_list, key, value: any(stats[key] < value for stats in stat_list)
        
        if check_g_condition(activation_stats, "dead_fraction", 0.5):
            return "dead_neurons"
        elif check_g_condition(gradient_stats, "norm", 1000) or check_g_condition(activation_stats, "std", 10.0):
            return "exploding_gradients"
        elif check_l_condition(gradient_stats, "norm", 1e-5) or check_l_condition(activation_stats, "std", 0.1):
            return "vanishing_gradients"
        else:
            return "healthy"
        
            
