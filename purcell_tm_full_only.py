#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from tm_greens import gxx_TM, gzz_TM

def _validate_stack_inputs(n_list, d_list, layer, z):
    if len(n_list) < 3:
        raise ValueError("n_list must contain at least 3 layers")
    if len(d_list) != len(n_list) - 1:
        raise ValueError("d_list length must be len(n_list)-1")
    if not (0 <= layer < len(n_list)):
        raise ValueError("layer index out of range")
    if layer >= len(d_list):
        raise ValueError("source layer must have finite thickness (layer < len(d_list))")
    if z < 0.0 or z > d_list[layer]:
        raise ValueError("z must satisfy 0 <= z <= d_list[layer]")


def purcell_TM_quad_full(
    n_list,
    d_list,
    layer,
    wl,
    z,
    kp_max_factor=1.0,
    epsabs=1e-8,
    epsrel=1e-6,
    limit=300,
):
    _validate_stack_inputs(n_list, d_list, layer, z)
    k0 = 2*np.pi / wl
    a, b = 0.0, kp_max_factor*k0

    def integrand(kp):
        gval = (
            gxx_TM(n_list, d_list, layer, z, layer, z, k0, kp)
            + gzz_TM(n_list, d_list, layer, z, layer, z, k0, kp)
        )
        return kp * (-np.imag(gval))

    integral, _ = quad(integrand, a, b, epsabs=epsabs, epsrel=epsrel, limit=limit)
    PF = (1/(2*np.pi)) * integral / k0
    return PF

# ---------- main ----------
def main():
    # Example: 3-layer stack n1|n2(d)|n3 using multilayer format.
    #n_list = [1.0,1.3,1.5,1.3,1.5,1.3,1.0]
    #d = 2000e-9
    #d_list = [0.0,0.3*d, 0.5*d, 0.01*d, 0.5*d, 0.3*d]
    #layer = 3
    #z = 0.5 * d_list[layer]
    n_list = [1.0, 2.52, 2.58, 2.52, 2.58, 2.52, 2.58, 2.52, 2.58, 2.52, 2.58, 2.52, 2.58, 2.52, 2.58, 2.52, 0.05-20j]
    d_list_um = [0.0, 0.0195, 0.003, 0.01, 0.003, 0.01, 0.003, 0.01, 0.003, 0.01, 0.003, 0.01, 0.003, 0.01, 0.003, 0.1595]
    d_list = [d_um * 1e-6 for d_um in d_list_um]
    layer = 8
    z = 0.5 * d_list[layer]
    wl_min, wl_max, points = 500e-9, 1000e-9, 150
    kp_max_factor = 1.0

    wls = np.linspace(wl_min, wl_max, points)
    PF_tm = np.array([
        purcell_TM_quad_full(
            n_list,
            d_list,
            layer,
            wl,
            z,
            kp_max_factor=kp_max_factor,
            epsabs=1e-8,
            epsrel=1e-6,
            limit=300,
        )
        for wl in wls
    ])

    plt.figure(figsize=(9,5))
    plt.plot(wls*1e9, PF_tm, label="PF_TM (gxx+gzz)")
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Purcell factor (TM, gxx+gzz)")
    d_layer = d_list[layer]
    plt.title(f"PF_TM vs wavelength @ layer={layer}, z={z/d_layer:.2f} d_layer")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("PF_TM_full_vs_lambda.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
