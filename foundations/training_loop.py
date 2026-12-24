import numpy as np
from numpy.typing import NDArray
from typing import Tuple


class Solution:
    def train(self, X: NDArray[np.float64], y: NDArray[np.float64], epochs: int, lr: float) -> Tuple[NDArray[np.float64], float]:
        # X: (n_samples, n_features)
        # y: (n_samples,) targets
        # epochs: number of training iterations
        # lr: learning rate
        #
        # Model: y_hat = X @ w + b
        # Loss: MSE = (1/n) * sum((y_hat - y)^2)
        # Initialize w = zeros, b = 0
        # return (np.round(w, 5), round(b, 5))
        n = X.shape[0]
        w = np.zeros(X.shape[1])
        b = 0

        for i in range(epochs):
            y_hat = self.forward(X, w, b)
            L = self.mse(y_hat, y, n)
            w, b = self.backward(X, y, y_hat, w, b, n, lr)
        return w.round(5), b.round(5)



    def forward(self, X: NDArray[np.float64], w: NDArray[np.float64], b: int):
        return X @ w + b
    
    def mse(self, y_hat: NDArray[np.float64], y: NDArray[np.float64], n):
        return np.mean((y_hat-y)**2)/n

    def backward(self, X: NDArray[np.float64], y: NDArray[np.float64], y_hat: NDArray[np.float64], w: NDArray[np.float64], b: NDArray[np.float64],n: int, lr: np.float64):
        dL_db = 2 * np.mean(y_hat - y)
        dL_dw = (2/n) * X.T @ (y_hat - y)

        w = w - lr * dL_dw
        b = b - lr * dL_db

        return w, b

