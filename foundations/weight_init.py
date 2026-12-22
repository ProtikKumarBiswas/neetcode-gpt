import torch
import torch.nn as nn
import math
from typing import List
import numpy as np


class Solution:

    def xavier_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Xavier/Glorot normal initialization
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        std_xavier = (2 / (fan_in + fan_out)) ** .5
        return (torch.randn((fan_out, fan_in)) * std_xavier).round(decimals=4).tolist()

    def kaiming_init(self, fan_in: int, fan_out: int) -> List[List[float]]:
        # Return a (fan_out x fan_in) weight matrix using Kaiming/He normal initialization (for ReLU)
        # Use torch.manual_seed(0) for reproducibility
        # Round to 4 decimal places and return as nested list
        torch.manual_seed(0)
        std_kaiming = (2 / fan_in) ** .5
        return (torch.randn((fan_out, fan_in)) * std_kaiming).round(decimals=4).tolist()



    def check_activations(self, num_layers: int, input_dim: int, hidden_dim: int, init_type: str) -> List[float]:
        # Forward random input through num_layers with the given init_type.
        # Use torch.manual_seed(0) once at the start.
        # Return the std of activations after each layer, rounded to 2 decimals.
        
        weight_meta = (
            [{'fan_in': input_dim, 'fan_out': hidden_dim}] +
            [{'fan_in': hidden_dim, 'fan_out': hidden_dim} for i in range(num_layers-1)]
        )

        weight_matrix = []

        torch.manual_seed(0)

        xavier_init = lambda fan_in, fan_out: torch.randn((fan_out, fan_in)) * (2 / (fan_in + fan_out)) ** .5
        kaiming_init = lambda fan_in, fan_out: torch.randn((fan_out, fan_in)) * (2 / fan_in) ** .5

        forward_prop = lambda x, w, activation: activation(x@w.T)

        for meta in weight_meta:
            if init_type == "xavier":
                weight_matrix.append(xavier_init(meta["fan_in"], meta["fan_out"]))
            elif init_type == "kaiming":
                weight_matrix.append(kaiming_init(meta["fan_in"], meta["fan_out"]))
            elif init_type == "random":
                weight_matrix.append(torch.randn(meta["fan_out"], meta["fan_in"]))
        
        x = torch.randn(1, input_dim)

        ret = []
        out = x

        for i in range(num_layers):
            out = forward_prop(out, weight_matrix[i], torch.relu)
            ret.append(round(out.std().item(), 2))
        
        return ret