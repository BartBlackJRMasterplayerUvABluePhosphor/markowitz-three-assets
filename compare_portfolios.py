"""Compare minimum-variance curves with and without short selling."""

import numpy as np
import matplotlib.pyplot as plt

from no_short_selling import markowitz as long_only
from short_selling import markowitz as with_shorts

COV = np.eye(3)


if __name__ == "__main__":
    targets = np.linspace(1.0, 3.0, 501)

    long_only_risks = []
    short_selling_risks = []

    for target in targets:
        weights = long_only(target)
        long_only_risks.append(np.sqrt(weights @ COV @ weights))

        weights, risk = with_shorts(target)
        short_selling_risks.append(risk)

    plt.figure(figsize=(9, 6))

    plt.plot(
        short_selling_risks,
        targets,
        label="Short selling allowed",
        color="purple",
        linewidth=2,
    )
    plt.plot(
        long_only_risks,
        targets,
        label="No short selling",
        color="orange",
        linestyle="--",
        linewidth=2,
    )
    plt.scatter(
        [1, 1, 1],
        [1, 2, 3],
        color="gray",
        label="Individual assets",
        zorder=5,
    )

    plt.xlabel("Portfolio Standard Deviation")
    plt.ylabel("Expected Portfolio Return")
    plt.title("Three-Asset Minimum-Variance Sets")
    plt.grid(alpha=0.2)
    plt.legend()
    plt.tight_layout()
    plt.savefig("portfolio_comparison.png", dpi=160)
    plt.show()
