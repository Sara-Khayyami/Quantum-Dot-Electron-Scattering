import numpy as np

from Original_MSc_Scattering_Validated import (
    components,
    ewald,
)

l = 3
m = 1
k = 1.0

cell = np.eye(2)
parallel = 2 * np.pi * np.array([0.1, 0.2])

eta_values = [0.0224, 0.0448, 0.0896]

reference = ewald(l, m, k, parallel, cell)

for eta in eta_values:

    terms = components(
        l, m, k, parallel, cell,
        eta, 8, 10
    )

    total = np.sum(terms)

    error = abs(total - reference)

    print("\nEta =", eta)
    print("D1 =", terms[0])
    print("D2 =", terms[1])
    print("D3 =", terms[2])
    print("Total =", total)
    print("Magnitude =", abs(total))
    print("Phase =", np.angle(total))
    print("Absolute error =", error)
