"""Three-asset Markowitz portfolios without short selling."""

import numpy as np
from scipy.optimize import minimize

MU = np.array([1.0, 2.0, 3.0])
COV = np.eye(3)


def markowitz(target):
    result = minimize(
        fun=lambda w: w @ COV @ w,
        x0=np.ones(3) / 3,
        jac=lambda w: 2 * COV @ w,
        method="SLSQP",
        bounds=[(0, 1)] * 3,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - 1,
                "jac": lambda w: np.ones(3),
            },
            {
                "type": "eq",
                "fun": lambda w: w @ MU - target,
                "jac": lambda w: MU,
            },
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


if __name__ == "__main__":
    for target in [1.2, 1.9, 2.8]:
        weights = markowitz(target)
        print(f"Target {target}: weights = {weights.round(6)}")
