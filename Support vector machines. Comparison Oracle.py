import numpy as np
import matplotlib.pyplot as plt
import random
import math
from typing import List
from scipy.optimize import minimize


def objective(x: np.ndarray, A: np.ndarray, b: np.ndarray) -> float:
    return x.T @ A.T @ A @ x


def gradient(x: np.ndarray, A: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 2 * A.T @ A @ x


def generate_A(d: int, n: int) -> np.ndarray:
    return np.random.randn(d, n)


def generate_b(A: np.ndarray) -> np.ndarray:
    return np.sum(A ** 2, axis=0)


def inexact_gradient(grad: np.ndarray, alpha: float) -> np.ndarray:
    norm = np.linalg.norm(grad)
    if norm == 0:
        return grad
    grad = grad / norm
    noise = alpha / math.sqrt(grad.shape[0])
    signs = np.random.choice([-1, 1], size=grad.shape)
    return grad + signs * noise


def lmo(grad: np.ndarray) -> np.ndarray:
    j = int(np.argmin(grad))
    s = np.zeros_like(grad)
    s[j] = 1.0
    return s


def frank_wolfe_standard(
    A: np.ndarray,
    b: np.ndarray,
    alpha: float,
    max_iter: int
) -> List[float]:
    x = np.ones(A.shape[1]) / A.shape[1]
    losses = [objective(x, A, b)]
    for t in range(max_iter):
        grad = inexact_gradient(gradient(x, A, b), alpha)
        s = lmo(grad)
        psi = 2.0 / (t + 2)
        x = (1 - psi) * x + psi * s
        losses.append(objective(x, A, b))
    return losses


def frank_wolfe_adaptive(
    A: np.ndarray,
    b: np.ndarray,
    L: float,
    alpha: float,
    max_iter: int
) -> List[float]:
    x = np.ones(A.shape[1]) / A.shape[1]
    losses = [objective(x, A, b)]
    L_k = 200.0
    L_min = 1.0
    c = 20
    D = 300
    M = 7500.0
    f = lambda x_: objective(x_, A, b)
    for _ in range(max_iter):
        grad = inexact_gradient(gradient(x, A, b), alpha)
        s = lmo(grad)
        d = s - x
        d_norm = np.linalg.norm(d)
        g = np.dot(grad, -d)
        L_k = max(L_min, L_k / 2)
        while True:
            if L_k * (d_norm ** 2) < 1e-12:
                psi = 1.0
                x = x + psi * d
                break
            psi = min(c * (alpha * d_norm + g) / (L_k * (D ** 2)), 1.0)
            lhs = f(x + psi * d)
            rhs = f(x) + psi * c * (-g) + psi * alpha * M * d_norm + (L_k / 2) * psi ** 2 * d_norm ** 2
            if lhs <= rhs + 1e-12:
                x = x + psi * d
                break
            L_k *= 2.0
        losses.append(objective(x, A, b))
    return losses


def plot_multiple_alphas(
    A: np.ndarray,
    b: np.ndarray,
    L: float,
    alphas: List[float],
    max_iter: int
) -> None:
    n = A.shape[1]
    cons = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
    bounds = [(0, 1) for _ in range(n)]
    res = minimize(
        fun=lambda x: objective(x, A, b),
        x0=np.ones(n) / n,
        jac=lambda x: gradient(x, A, b),
        method='SLSQP',
        bounds=bounds,
        constraints=cons,
        options={'ftol': 1e-15, 'maxiter': 2000}
    )
    f_star = res.fun
    fig, axes = plt.subplots(1, len(alphas), figsize=(18, 4.5))
    for i, alpha in enumerate(alphas):
        losses1 = frank_wolfe_standard(A, b, alpha, max_iter)
        losses2 = frank_wolfe_adaptive(A, b, L, alpha, max_iter)
        gap1 = np.maximum(np.array(losses1) - f_star, 1e-16)
        gap2 = np.maximum(np.array(losses2) - f_star, 1e-16)
        ax = axes[i]
        ax.plot(gap1, linewidth=2)
        ax.plot(gap2, linewidth=2)
        ax.set_title(rf"$\alpha = {alpha}$")
        ax.set_yscale("log")
        ax.grid(True)
        if i == 0:
            ax.legend(["Standard Frank-Wolfe", "Robust Frank-Wolfe (Algorithm 3)"])
    fig.supxlabel("Iteration")
    fig.supylabel(r"$f(x_k) - f^*$")
    plt.tight_layout()
    plt.show()


def main():
    n_samples = 1500
    d_features = 500
    np.random.seed(2026)
    A = generate_A(d_features, n_samples)
    b = generate_b(A)
    L = 2 * np.linalg.norm(A, 2) ** 2
    print(L)
    plot_multiple_alphas(A, b, L, alphas=[0.1, 0.5, 0.9, 0.999], max_iter=500)


if __name__ == "__main__":
    main()