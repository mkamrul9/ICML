"""Independent cached PCG columns and symmetric reduced inverse equations."""

import numpy as np

from poisson_2d import pack_summary


class PCGColumns:
    """Advance diagonally preconditioned CG independently for each fixed RHS."""

    def __init__(self, matrix, width):
        self.matrix = matrix
        self.inverse_diagonal = 1 / np.diag(matrix)
        self.x = np.zeros((matrix.shape[0], width))
        self.residual = np.zeros_like(self.x)
        self.direction = np.zeros_like(self.x)
        self.rho = np.zeros(width)
        self.threshold = np.zeros(width)
        self.completed = np.zeros(width, dtype=int)

    def advance(self, indices, rhs, steps):
        missing = steps - self.completed[indices]
        if np.any(missing < 0):
            raise ValueError("Cached PCG columns cannot go backward.")
        fresh = self.completed[indices] == 0
        columns = indices[fresh]
        residual = rhs[:, fresh]
        scaled = self.inverse_diagonal[:, None] * residual
        self.residual[:, columns] = residual
        self.direction[:, columns] = scaled
        self.rho[columns] = np.sum(residual * scaled, axis=0)
        self.threshold[columns] = 1e-26 * self.rho[columns]
        for count in np.unique(missing):
            group = indices[missing == count]
            for _ in range(count):
                active = group[self.rho[group] > self.threshold[group]]
                if active.size == 0:
                    break
                direction = self.direction[:, active]
                product = self.matrix @ direction
                denominator = np.sum(direction * product, axis=0)
                if np.any(denominator <= 0) or not np.all(np.isfinite(denominator)):
                    raise ArithmeticError("PCG requires a positive definite local inverse block.")
                rho = self.rho[active]
                alpha = rho / denominator
                self.x[:, active] += alpha * direction
                residual = self.residual[:, active] - alpha * product
                scaled = self.inverse_diagonal[:, None] * residual
                next_rho = np.sum(residual * scaled, axis=0)
                self.direction[:, active] = scaled + (next_rho / rho) * direction
                self.residual[:, active] = residual
                self.rho[active] = next_rho
        self.completed[indices] = steps
        # Charge the requested column iterations even when convergence freezes a column.
        return self.x[:, indices], int(missing.sum())


def pcg_eliminations(A, rhs, budgets):
    columns = PCGColumns(A, rhs.shape[1])
    indices = np.arange(rhs.shape[1])
    return {steps: columns.advance(indices, rhs, steps)[0] for steps in sorted(budgets)}


def variational_summary(system, lift, B, eliminated, dtype=">f8"):
    """Substitute an affine approximate recovery map into the local Lagrangian."""
    X, x_d = eliminated[:, :-1], eliminated[:, -1]
    residual = np.column_stack((B, system.d)) - system.A @ eliminated
    matrix = lift.T @ system.C @ lift - B.T @ X - X.T @ residual[:, :-1]
    rhs = lift.T @ system.e - B.T @ x_d - X.T @ residual[:, -1]
    return pack_summary((matrix + matrix.T) * 0.5, rhs, dtype)
