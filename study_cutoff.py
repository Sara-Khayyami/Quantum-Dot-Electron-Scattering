import numpy as np
import time

from Original_MSc_Scattering_Validated import (
    components,
    ewald,
)

l = 3
m = 1
k = 1.0

cell = np.eye(2)
parallel = 2 * np.pi * np.array([0.1, 0.2])

eta = 0.0448

reference = ewald(l, m, k, parallel, cell)

cutoffs = [
    (1, 2),
    (2, 3),
    (3, 4),
    (4, 5),
    (5, 6),
    (6, 8),
    (8, 10),
]

print("Real  Reciprocal  Relative error     Time (s)")

for real_cut, recip_cut in cutoffs:

    start = time.perf_counter()

    terms = components(
        l, m, k, parallel, cell,
        eta, real_cut, recip_cut
    )

    total = np.sum(terms)

    elapsed = time.perf_counter() - start

    error = abs(total - reference) / abs(reference)

    print(
        f"{real_cut:4d}  "
        f"{recip_cut:10d}  "
        f"{error:14.6e}  "
        f"{elapsed:10.6f}"
    )
