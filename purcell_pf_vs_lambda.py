#!/usr/bin/env python3
# Purcell factor (TE only) in a multilayer stack.
# - Computes PF using trapezoid and SciPy quad integration schemes
# - Scans over wavelength and plots PF_vs_lambda.png
# - Uses -Im{gyy} in the kp integral to match the legacy script convention
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from te_greens import gyy_TE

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


# ---------- Purcell factor: trapezoid ----------
def purcell_TE_trapz(n_list, d_list, layer, wl, z, kp_max_factor=2.0, num_kp=4000):
    _validate_stack_inputs(n_list, d_list, layer, z)
    k0 = 2*np.pi / wl
    kp = np.linspace(0.0, kp_max_factor*k0, num_kp)
    gvals = np.array([
        gyy_TE(n_list, d_list, layer, z, layer, z, k0, kpi)
        for kpi in kp
    ])
    integrand = kp * (-np.imag(gvals))
    """PF = (1/(2*np.pi)) * np.trapz(integrand, kp)"""
#    PF = (1/(2*np.pi)) * np.trapz(integrand, kp) / k0   # ★ 多除一個 k0
    PF = (1/(2*np.pi)) * np.trapezoid(integrand, kp) / k0
    return PF

def purcell_TE_quad(
    n_list,
    d_list,
    layer,
    wl,
    z,
    kp_max_factor=3.0,
    epsabs=1e-8,
    epsrel=1e-6,
    limit=300,
):
    _validate_stack_inputs(n_list, d_list, layer, z)
    k0 = 2*np.pi / wl
    a, b = 0.0, kp_max_factor*k0

    def integrand(kp):
        gval = gyy_TE(n_list, d_list, layer, z, layer, z, k0, kp)
        return kp * (-np.imag(gval))

    integral, _ = quad(integrand, a, b, epsabs=epsabs, epsrel=epsrel, limit=limit)
    PF = (1/(2*np.pi)) * integral / k0
    return PF

def main():
    # ----- parameters -----
    # Thickness values are specified in micrometers and converted to meters.
    n_list = [1.0, 2.52, 2.58, 2.52, 2.58, 2.52, 2.58, 2.52, 2.58, 2.52, 2.58, 2.52, 2.58, 2.52, 2.58, 2.52, 0.05-20j]
    d_list_um = [0.0, 0.0195, 0.003, 0.01, 0.003, 0.01, 0.003, 0.01, 0.003, 0.01, 0.003, 0.01, 0.003, 0.01, 0.003, 0.1595]
    d_list = [d_um * 1e-6 for d_um in d_list_um]
    layer = 8
    z = 0.5 * d_list[layer]
    #n_list = [1.0,1.3,1.5,1.3,1.5,1.3,1.0]
    #d = 2000e-9
    #d_list = [0.0,0.3*d, 0.5*d, 0.01*d, 0.5*d, 0.3*d]
    #layer = 3

    wl_min, wl_max, points = 500e-9, 1000e-9, 150
    kp_max_factor = 1.0

    quad_precision = "high"  # options: "normal", "high"
    quad_cfg = {
        "normal": {"epsabs": 1e-8, "epsrel": 1e-6, "limit": 300},
        "high": {"epsabs": 1e-11, "epsrel": 1e-9, "limit": 2000},
    }
    if quad_precision not in quad_cfg:
        raise ValueError("quad_precision must be 'normal' or 'high'")
    qcfg = quad_cfg[quad_precision]

    # scan wavelength
    wls = np.linspace(wl_min, wl_max, points)
    PF_tr = np.empty(points)
    PF_qd = np.empty(points)

    for i, wl in enumerate(wls):
        PF_tr[i] = purcell_TE_trapz(n_list, d_list, layer, wl, z,
                                    kp_max_factor=kp_max_factor, num_kp=2000)
        PF_qd[i] = purcell_TE_quad(
            n_list,
            d_list,
            layer,
            wl,
            z,
            kp_max_factor=kp_max_factor,
            epsabs=qcfg["epsabs"],
            epsrel=qcfg["epsrel"],
            limit=qcfg["limit"],
        )

    denom_q = np.maximum(np.abs(PF_qd), 1e-16)
    rel_tr_qd = np.max(np.abs(PF_tr - PF_qd) / denom_q)
    print(
        f"quad precision={quad_precision}, epsabs={qcfg['epsabs']:.1e}, "
        f"epsrel={qcfg['epsrel']:.1e}, limit={qcfg['limit']}"
    )
    print(f"Max relative diff (trapz vs quad) across scan: {rel_tr_qd:.3e}")

    # plot PF vs lambda
    plt.figure(figsize=(9,5))
    plt.plot(wls*1e9, PF_tr, label="PF_TE vs lambda (trapz)")
    plt.plot(wls*1e9, PF_qd, "--", label="PF_TE vs lambda (quad)")
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Purcell factor (TE)")
    d_layer = d_list[layer]
    plt.title(f"PF_TE vs wavelength @ layer={layer}, z={z/d_layer:.2f} d_layer")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("PF_vs_lambda.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
