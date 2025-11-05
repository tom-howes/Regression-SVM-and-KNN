import numpy as np
from sklearn.metrics import pairwise_kernels

class KRR:

    def __init__(self, kernel: str, alpha, **kernel_params):
        self.kernel = kernel
        self.alpha = alpha
        self.kernel_params = kernel_params
        self.X_train = None
    
    def fit(self, X, y):
        m = X.shape[0]
        self.X_train = X

        if self.kernel == 'linear':
            K = pairwise_kernels(X, X, metric='linear')
        if self.kernel == 'rbf':
            K = pairwise_kernels(X, X, metric='rbf', **self.kernel_params)
        if self.kernel == 'polynomial':
            K = pairwise_kernels(X, X, metric='polynomial', **self.kernel_params)

        K_l2_reg = K + self.alpha * np.eye(m)

        self.alpha_weights = np.linalg.inv(K_l2_reg) @ y
        return self.alpha_weights
    
    def predict(self, X):
        if self.kernel == 'linear':
            K = pairwise_kernels(X, self.X_train, metric='linear')
        if self.kernel == 'rbf':
            K = pairwise_kernels(X, self.X_train, metric='rbf', **self.kernel_params)
        if self.kernel == 'polynomial':
            K = pairwise_kernels(X, self.X_train, metric='polynomial', **self.kernel_params)
        return K @ self.alpha_weights

