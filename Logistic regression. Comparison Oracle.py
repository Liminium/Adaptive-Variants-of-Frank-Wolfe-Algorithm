from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.datasets import load_svmlight_file
from scipy.sparse.linalg import svds
from DP import comparison_gde


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def logistic_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    z = X @ w
    return np.mean(np.logaddexp(0, -y * z))


def logistic_gradient(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = X @ w
    prob = sigmoid(-y * z)
    return -(X.T @ (y * prob)) / y.size


def add_gradient_noise(grad: np.ndarray, alpha: float) -> np.ndarray:
    norm = np.linalg.norm(grad)
    if norm == 0:
        return grad

    noise_dir = np.random.randn(*grad.shape)
    noise_dir /= np.linalg.norm(noise_dir)

    return grad + alpha * norm * noise_dir


def l2_ball_linear_minimization(
        grad: np.ndarray,
        tau: float,
) -> np.ndarray:
    if np.allclose(grad, 0):
        return np.zeros_like(grad)
    return -tau * grad / np.linalg.norm(grad)


def frank_wolfe_standard(
        X: np.ndarray,
        y: np.ndarray,
        alpha: float,
        L,
        tau: float = 1.0,
        max_iter: int = 500
) -> Tuple[np.ndarray, List[float]]:
    w = np.zeros(X.shape[1])
    losses = [logistic_loss(w, X, y)]

    for t in range(1, max_iter + 1):
        grad = add_gradient_noise(logistic_gradient(w, X, y), alpha)

        s = l2_ball_linear_minimization(grad, tau)
        psi = 2.0 / (t + 2)

        w = (1 - psi) * w + psi * s
        losses.append(logistic_loss(w, X, y))

    return losses


def frank_wolfe_adaptive(
        X: np.ndarray,
        y: np.ndarray,
        alpha: float,
        L: float,
        tau: float,
        max_iter: int,
) -> List[float]:
    w = np.zeros(X.shape[1])
    losses = [logistic_loss(w, X, y)]

    L_k = max(1.0, L)
    L_min = 1.0
    M = 200
    c = 0.05
    D = 300

    for _ in range(max_iter):
        grad = add_gradient_noise(logistic_gradient(w, X, y), alpha)

        s = l2_ball_linear_minimization(grad, tau)
        d = s - w
        d_norm = np.linalg.norm(d)
        g = np.dot(grad, -d)
        L_k = max(L_min, L_k / 2)

        while True:
            psi = min(c * (alpha * d_norm + g) / (L_k * D ** 2), 1.0)
            lhs = logistic_loss(w + psi * d, X, y)
            rhs = logistic_loss(w, X, y) + psi * c * (-g) + psi * alpha * M * d_norm + (
                        L_k / 2) * psi ** 2 * d_norm ** 2

            if lhs <= rhs + 1e-12:
                w = w + psi * d
                break

            L_k *= 2

        losses.append(logistic_loss(w, X, y))

    return losses


def compute_optimum(
        X: np.ndarray,
        y: np.ndarray,
        tau: float
) -> float:
    dim = X.shape[1]

    result = minimize(
        fun=lambda w: logistic_loss(w, X, y),
        x0=np.zeros(dim),
        jac=lambda w: logistic_gradient(w, X, y),
        method='SLSQP',
        constraints={'type': 'ineq', 'fun': lambda w: tau - np.linalg.norm(w, ord=2)},
        options={'ftol': 1e-14, 'maxiter': 2000}
    )

    return result.fun

def plot_multiple_alphas(
        X: np.ndarray,
        y: np.ndarray,
        L: float,
        alphas: List[float],
        max_iter: int = 500,
        tau: float = 500,
) -> None:

    f_star = compute_optimum(X, y, tau)

    fig, axes = plt.subplots(1, len(alphas), figsize=(18, 4.5))

    for i, alpha in enumerate(alphas):
        s_losses = frank_wolfe_standard(X, y, alpha, L, tau, max_iter)
        a_losses = frank_wolfe_adaptive(X, y, alpha, L, tau, max_iter)

        gap_s = np.maximum(np.array(s_losses) - f_star, 1e-16)
        gap_a = np.maximum(np.array(a_losses) - f_star, 1e-16)

        ax = axes[i]
        ax.plot(gap_s, linewidth=2)
        ax.plot(gap_a, linewidth=2)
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
    X, y = load_svmlight_file("a2a.txt")
    L = (svds(X, k=1, return_singular_vectors=False)[0] ** 2) / (4 * X.shape[0])
    plot_multiple_alphas(X, y, L, alphas=[0.1, 0.5, 0.9, 0.999])


if __name__ == "__main__":
    main()
