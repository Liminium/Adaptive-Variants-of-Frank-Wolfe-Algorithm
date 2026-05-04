import numpy as np
import matplotlib.pyplot as plt
from typing import List
from scipy.optimize import minimize


def objective(x: np.ndarray, A: np.ndarray) -> float:
    return x.T @ A.T @ A @ x


def gradient(x: np.ndarray, A: np.ndarray) -> np.ndarray:
    return 2 * A.T @ A @ x


def inexact_gradient(grad: np.ndarray, alpha: float) -> np.ndarray:
    noise = np.random.randn(*grad.shape)
    noise /= np.linalg.norm(noise)
    return grad + alpha * np.linalg.norm(grad) * noise


def lmo(grad: np.ndarray) -> np.ndarray:
    s = np.zeros_like(grad)
    s[np.argmin(grad)] = 1.0
    return s


def frank_wolfe_standard(
    A: np.ndarray,
    alpha: float,
    max_iter: int
) -> List[float]:
    x = np.ones(A.shape[1]) / A.shape[1]
    losses = [objective(x, A)]
    for t in range(max_iter):
        grad = inexact_gradient(gradient(x, A), alpha)
        s = lmo(grad)
        psi = 2.0 / (t + 2)
        x = (1 - psi) * x + psi * s
        losses.append(objective(x, A))
    return losses


def frank_wolfe_adaptive(
    A: np.ndarray,
    alpha: float,
    L: float,
    max_iter: int
) -> List[float]:
    x = np.ones(A.shape[1]) / A.shape[1]
    losses = [objective(x, A)]
    L_k = 2000.0
    L_min = 2000.0
    M_k = np.inf
    for _ in range(max_iter):
        grad = inexact_gradient(gradient(x, A), alpha)
        grad_norm = np.linalg.norm(grad)
        M_k = min(M_k, grad_norm)
        s = lmo(grad)
        d = s - x
        d_norm = np.linalg.norm(d)
        g = -np.dot(grad, d)
        L_k = max(L_min, L_k / 2)
        while True:
            eta = (g + (alpha / (1 - alpha)) * M_k * d_norm) / (L_k * d_norm**2)
            theta = (g + (2 - alpha) * M_k * d_norm) / (L_k * d_norm**2)
            psi = min(1.0, eta, theta)
            lhs = objective(x + psi * d, A)
            rhs = objective(x, A) + psi * ((alpha / (1 - alpha)) * grad_norm * d_norm - g) + (L_k / 2) * psi**2 * d_norm**2
            if lhs <= rhs + 1e-12:
                x = (1 - psi) * x + psi * s
                break
            L_k *= 2
        losses.append(objective(x, A))
    return losses


def plot_multiple_alphas(
    A: np.ndarray,
    L: float,
    alphas: List[float],
    max_iter: int
) -> None:
    n = A.shape[1]
    cons = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
    bounds = [(0, 1) for _ in range(n)]
    res = minimize(
        fun=lambda x: objective(x, A),
        x0=np.ones(n) / n,
        jac=lambda x: gradient(x, A),
        method='SLSQP',
        bounds=bounds,
        constraints=cons,
        options={'ftol': 1e-15, 'maxiter': 2000}
    )
    f_star = res.fun
    fig, axes = plt.subplots(1, len(alphas), figsize=(18, 4.5))
    for i, alpha in enumerate(alphas):
        losses1 = frank_wolfe_standard(A, alpha, max_iter)
        losses2 = frank_wolfe_adaptive(A, alpha, L, max_iter)
        gap1 = np.maximum(np.array(losses1) - f_star, 1e-16)
        gap2 = np.maximum(np.array(losses2) - f_star, 1e-16)
        ax = axes[i]
        ax.plot(gap1, linewidth=2)
        ax.plot(gap2, linewidth=2)
        ax.set_title(rf"$\alpha = {alpha}$")
        ax.set_yscale("log")
        ax.grid(True)
        if i == 0:
            ax.legend(["Standard Frank-Wolfe", "Robust Frank-Wolfe (Algorithm 2)"])
    fig.supxlabel("Iteration")
    fig.supylabel(r"$f(x_k) - f^*$")
    plt.tight_layout()
    plt.show()


def main():
    d_dim = 100
    n_samples = 500
    np.random.seed(2026)
    A = np.random.randn(d_dim, n_samples)
    L = 2 * np.linalg.norm(A, 2) ** 2
    print(L)
    plot_multiple_alphas(A, L, alphas=[0.1, 0.5, 0.9, 0.999], max_iter=500)


if __name__ == "__main__":
    main()