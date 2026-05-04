from typing import List
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from scipy.sparse.linalg import svds
from sklearn.datasets import load_svmlight_file


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def logistic_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    z = X @ w
    return np.mean(np.logaddexp(0, -y * z))


def logistic_gradient(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = X @ w
    probs = sigmoid(-y * z)
    grad = -(X.T @ (y * probs)) / y.size
    return np.asarray(grad).ravel()


def add_gradient_noise(grad: np.ndarray, alpha: float) -> np.ndarray:
    norm = np.linalg.norm(grad)
    if norm == 0:
        return grad

    noise_dir = np.random.randn(*grad.shape)
    noise_dir /= np.linalg.norm(noise_dir)

    return grad + alpha * norm * noise_dir


def l2_linear_minimization(
        grad: np.ndarray,
        radius: float,
) -> np.ndarray:
    if np.allclose(grad, 0):
        return np.zeros_like(grad)

    return -radius * grad / np.linalg.norm(grad)


def frank_wolfe_standard(
        X: np.ndarray,
        y: np.ndarray,
        alpha: float,
        tau: float = 1.0,
        max_iter: int = 500
) -> List[float]:
    w = np.zeros(X.shape[1])
    losses = [logistic_loss(w, X, y)]

    for t in range(1, max_iter + 1):
        grad = logistic_gradient(w, X, y)
        grad = add_gradient_noise(grad, alpha)

        s = l2_linear_minimization(grad, tau)
        psi = 2.0 / (t + 2)

        w = (1 - psi) * w + psi * s
        losses.append(logistic_loss(w, X, y))

    return losses


def frank_wolfe_adaptive(
        X: np.ndarray,
        y: np.ndarray,
        L0: float,
        alpha: float,
        tau: float = 10.0,
        max_iter: int = 100
) -> List[float]:
    w = np.zeros(X.shape[1])
    losses = [logistic_loss(w, X, y)]

    L_k = max(1.0, L0)
    L_min = 1.0
    M_k = np.inf

    for _ in range(max_iter):
        grad = add_gradient_noise(logistic_gradient(w, X, y), alpha)

        grad_norm = np.linalg.norm(grad)
        L_k = max(L_min, L_k / 2)

        s = l2_linear_minimization(grad, tau)
        d = s - w

        d_norm = np.linalg.norm(d)
        g_k = -np.dot(grad, d)

        M_k = min(M_k, grad_norm)

        while True:
            eta = (g_k + (alpha / (1 - alpha)) * M_k * d_norm) / (L_k * d_norm ** 2)
            theta = (g_k + (1 - alpha) * M_k * d_norm) / (L_k * d_norm ** 2)
            psi = min(1.0, eta, theta)

            lhs = logistic_loss(w + psi * d, X, y)
            rhs = (
                    logistic_loss(w, X, y)
                    + psi * (np.dot(grad, d) + (alpha / (1 - alpha)) * grad_norm * d_norm)
                    + (L_k / 2) * psi ** 2 * d_norm ** 2
            )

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
        fun=logistic_loss,
        x0=np.zeros(dim),
        args=(X, y),
        jac=logistic_gradient,
        method="SLSQP",
        constraints={"type": "ineq", "fun": lambda w: tau - np.linalg.norm(w)},
        options={"ftol": 1e-14},
    )

    return result.fun


def plot_results(
        X: np.ndarray,
        y: np.ndarray,
        L: float,
        alphas: List[float] = (0.1, 0.5, 0.9, 0.999),
        max_iter: int = 500,
        tau: float = 10.0,
) -> None:

    f_star = compute_optimum(X, y, tau)

    fig, axes = plt.subplots(1, len(alphas), figsize=(16, 4))

    for i, alpha in enumerate(alphas):
        std_losses = frank_wolfe_standard(X, y, alpha, tau, max_iter)
        ada_losses = frank_wolfe_adaptive(X, y, L, alpha, tau, max_iter)

        ax = axes[i]

        ax.plot(np.array(std_losses) - f_star)
        ax.plot(np.array(ada_losses) - f_star)

        ax.set_yscale("log")
        ax.set_title(f"alpha = {alpha}")
        ax.grid(True)
        ax.legend()

        if i == 0:
            ax.legend(["Standard Frank-Wolfe", "Robust Frank-Wolfe (Algorithm 2)"])
    fig.supxlabel("Iteration")
    fig.supylabel("f(x_k) - f*")

    plt.tight_layout()
    plt.show()


def main() -> None:
    X, y = load_svmlight_file("a2a.txt")

    n = X.shape[0]
    spectral_norm = svds(X, k=1, return_singular_vectors=False)[0]
    L = (spectral_norm ** 2) / (4 * n)
    print(L)

    plot_results(X, y, L)


if __name__ == "__main__":
    main()
