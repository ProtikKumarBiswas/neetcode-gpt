import numpy as np
from typing import Tuple, List


class Solution:
    def batch_norm(self, x: List[List[float]], gamma: List[float], beta: List[float],
                   running_mean: List[float], running_var: List[float],
                   momentum: float, eps: float, training: bool) -> Tuple[List[List[float]], List[float], List[float]]:
        # During training: normalize using batch statistics, then update running stats
        # During inference: normalize using running stats (no batch stats needed)
        # Apply affine transform: y = gamma * x_hat + beta
        # Return (y, running_mean, running_var), all rounded to 4 decimals as lists

        esp = 1e-5
        x = np.array(x)
        gamma = np.array(gamma)
        beta = np.array(beta)
        running_mean = np.array(running_mean)
        running_var = np.array(running_var)
        
        mean_b = np.mean(x, axis=0)
        var_b = np.var(x, axis=0)

        if training:
            running_mean = (1 - momentum) * running_mean + momentum * mean_b
            running_var = (1 - momentum) * running_var + momentum * var_b
            x_hat = (x - mean_b) / np.sqrt(var_b + esp)
        else:
            x_hat = (x - running_mean) / np.sqrt(running_var + esp)

        y = gamma * x_hat + beta

        return y.round(4), running_mean.round(4), running_var.round(4)

        

