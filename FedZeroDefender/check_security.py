"""Fast end-to-end transport test on a small vector using full 2048-bit keys."""

from fzd.security import setup, epsilon
import numpy as np

if __name__ == "__main__":
    clients, server, audit = setup(3)
    x = np.random.default_rng(0).normal(size=(3, 155))
    w = [0.25, 0.25, 0.5]
    packets = [c.upload(audit.public, 0, a) for c, a in zip(clients, x)]
    for p in packets:
        server.verify(p, 0)
        audit.verify(p, 0)
    result, s = server.combine(audit.public, packets, w)
    error = np.max(np.abs(audit.read(result, x.shape[1], s) - w @ x))
    print("Max absolute error", error)
    assert error < 1e-5
    print(
        "Illustrative integer-order RDP bound using fixed sampling assumptions",
        epsilon(0.00073, 68900, 0.58, 50, hist_noise=50),
    )
