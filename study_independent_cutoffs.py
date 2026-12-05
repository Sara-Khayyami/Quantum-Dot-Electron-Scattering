import numpy as np

from Original_MSc_Scattering_Validated import (
    components,
    ewald,
)

l, m = 3, 1
k = 1.0

cell = np.eye(2)
parallel = 2 * np.pi * np.array([0.1, 0.2])

eta = 0.0448

reference = ewald(l, m, k, parallel, cell)


def relative_error(real_cut, recip_cut):

    total = components(
        l, m, k, parallel, cell,
        eta, real_cut, recip_cut
    ).sum()

    return abs(total - reference) / abs(reference)


print("\nREAL-SPACE CONVERGENCE")
print("Reciprocal cutoff fixed at 10")

for n in range(1, 9):

    error = relative_error(n, 10)

    print(f"Real cutoff = {n:2d} | Error = {error:.6e}")


print("\nRECIPROCAL-SPACE CONVERGENCE")
print("Real cutoff fixed at 8")

for n in range(1, 11):

    error = relative_error(8, n)

    print(f"Reciprocal cutoff = {n:2d} | Error = {error:.6e}")
