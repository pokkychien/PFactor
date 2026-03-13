"""
TE Green's function engine for multilayer structures.

Goal:
    Compute G_yy(l_obs, l_src, z_obs, z_src, k_parallel)
    using a clean 5-level architecture:

        Level 1: q list (per layer)
        Level 2: TE reflection recursion (R_down, R_up)
        Level 3: same-layer f1, f2 amplitudes (local)
        Level 4: propagation between layers (down/up)
        Level 5: assemble full TE Green's function G_yy

This is a collaborative development skeleton.
"""


import numpy as np
from multilayer_reflectance import (
    RF_multilayer,
    RB_multilayer,
    RF_multilayer_hybrid_finite,
    RB_multilayer_hybrid_finite,
)

# ------------------------------------------------------------
# Level 1: q(k_parallel) per layer
# ------------------------------------------------------------
def compute_q_list(n_list, k0, kp):
    """  Return q_list for all layers."""
    eps_list = np.array(n_list)**2
    q_list = np.sqrt(kp**2 - eps_list * k0**2 + 0j) / k0
    return q_list

def compute_interface_params_up_down(n_list, d_list, k0, kp, polarization="TE"):
    """
    Returns two lists:
        params_down[L] : for crossing interface L downward (layer L → L+1)
        params_up[L]   : for crossing interface L upward   (layer L+1 → L)

    Each params_down[L] / params_up[L] contains:
        q_up      : q in layer L      (source side)
        q_down    : q in layer L+1    (destination side)
        x         : exp(-q_up * k0 * d_list[L])  # SAME for up/down
        wp, wq    : jump coefficients for recursion
    """
    N = len(n_list)
    eps = np.array(n_list) ** 2
    kp2 = kp ** 2
    params_down = []
    params_up = []

    for L in range(N - 1):
        q_up_layer   = np.sqrt(kp2 - eps[L]   * k0**2 + 0j) / k0
        q_down_layer = np.sqrt(kp2 - eps[L+1] * k0**2 + 0j) / k0
        xL = np.exp(- q_up_layer * k0 * d_list[L])

        if polarization.upper() == "TE":
            wn_down = q_down_layer / q_up_layer
            wn_up   = q_up_layer   / q_down_layer
        else:   # TM
            wn_down = (q_down_layer / q_up_layer) * (eps[L] / eps[L+1])
            wn_up   = (q_up_layer   / q_down_layer) * (eps[L+1] / eps[L])

        wm = 1.0
        wp_down = wm + wn_down
        wq_down = wm - wn_down
        wp_up = wm + wn_up
        wq_up = wm - wn_up

        params_down.append({"q_up": q_up_layer,"q_down": q_down_layer,"x": xL,"wp": wp_down,"wq": wq_down})
        params_up.append({"q_up": q_up_layer,"q_down": q_down_layer,"x": xL,"wp": wp_up,"wq": wq_up})

    return params_down, params_up

def compute_RF_all(n_list, d_list, k0, kp, polarization="TE"):
    """
    RF_all[j] = reflection seen when standing at TOP of layer j, looking downward.
    
    NOTE: The sign is flipped at the end to match the phase convention in the
    Green's function cavity term. The Fresnel formula gives r = (q1-q2)/(q1+q2),
    but the cavity term uses exp(+q*k0*z)*RF where exp(+q*k0*z) represents a
    wave traveling toward +z. For correct interference, RF needs a sign flip.
    """
    params_down, params_up = compute_interface_params_up_down(n_list, d_list, k0, kp, polarization)
    N = len(n_list)
    RF_all = [0.0 + 0.0j] * N
    r_eff = 0.0 + 0.0j

    # recursion from bottom to top
    # interfaces are L = 0...(N-2), between layer L and L+1
    for L in range(N-2, -1, -1):
        p = params_down[L]
        wp = p["wp"]
        wq = p["wq"]
        x  = p["x"]      # exponential through layer L (downward)

        # downward recursion formula:
        # r_new = x^2 * (wq + wp * r_old) / (wp + wq * r_old)
        num = wq + wp * r_eff
        den = wp + wq * r_eff
        r_eff = x * (num / den) * x   # x^2 * (bl/al)
        RF_all[L] = r_eff

    RF_all[N-1] = 0.0 + 0.0j   # bottom semi-infinite region
    
    # Note: DO NOT apply sign flip to RF.
    # Energy conservation test shows that flipping RF causes 
    # total power in air > 2/3, violating energy conservation.
    # Without flip: backward power > 1/3 (correct - reflection enhances backward)
    
    return RF_all


def compute_RF_all_hybrid_finite(
    n_list,
    d_list,
    k0,
    kp,
    polarization="TE",
    finite_layer=None,
    n_bounce=None,
):
    """
    Hybrid finite-bounce version of compute_RF_all.

    RF_all[j] is still the reflection seen at the top of layer j looking downward,
    but at recursion indices listed in finite_layer we use finite-bounce summation.

    If finite_layer is None or n_bounce is None, this function falls back to
    compute_RF_all (closed-form infinite recursion).
    """
    if finite_layer is None or n_bounce is None:
        return compute_RF_all(n_list, d_list, k0, kp, polarization=polarization)

    finite_layers = np.atleast_1d(finite_layer).astype(int).tolist()
    n_bounces = np.atleast_1d(n_bounce).astype(int).tolist()

    if len(finite_layers) == 0:
        raise ValueError("finite_layer cannot be empty")

    if len(n_bounces) == 1 and len(finite_layers) > 1:
        n_bounces = n_bounces * len(finite_layers)
    elif len(n_bounces) != len(finite_layers):
        raise ValueError("n_bounce must be one value or match finite_layer length")

    finite_map = dict(zip(finite_layers, n_bounces))
    if any(nb < 1 for nb in finite_map.values()):
        raise ValueError("all n_bounce values must be >= 1")

    params_down, _ = compute_interface_params_up_down(n_list, d_list, k0, kp, polarization)
    N = len(n_list)
    RF_all = [0.0 + 0.0j] * N
    r_eff = 0.0 + 0.0j

    for L in range(N - 2, -1, -1):
        p = params_down[L]
        wp = p["wp"]
        wq = p["wq"]
        x = p["x"]

        if L in finite_map:
            n_bounce_L = finite_map[L]
            r01 = wq / wp
            r10 = -r01

            ratio = r10 * r_eff
            first_internal = (1.0 - r01**2) * r_eff

            total = r01
            term = first_internal
            for _ in range(n_bounce_L):
                total += term
                term *= ratio
            r_eff = x * total * x
        else:
            num = wq + wp * r_eff
            den = wp + wq * r_eff
            r_eff = x * (num / den) * x

        RF_all[L] = r_eff

    RF_all[N - 1] = 0.0 + 0.0j
    return RF_all


def compute_RB_all(n_list, d_list, k0, kp, polarization="TE"):
    """
    RB_all[j] = reflection seen when standing at BOTTOM of layer j, looking upward.
    Implemented using params_up (wp, wq, x), equivalent to original RB_multilayer().
    """
    params_down, params_up = compute_interface_params_up_down(n_list, d_list, k0, kp, polarization)
    N = len(n_list)
    RB_all = [0.0 + 0.0j] * N
    r_eff = 0.0 + 0.0j

    # recursion from top to bottom
    for L in range(0, N-1):
        p = params_up[L]
        wp = p["wp"]
        wq = p["wq"]
        x  = p["x"]      # exponential through layer L (upward)
        xr = x * r_eff * x
        num = wq + wp * xr
        den = wp + wq * xr
        r_eff = num / den
        RB_all[L+1] = r_eff

    RB_all[0] = 0.0 + 0.0j   # top semi-infinite region
    return RB_all


def compute_RB_all_hybrid_finite(
    n_list,
    d_list,
    k0,
    kp,
    polarization="TE",
    finite_layer=None,
    n_bounce=None,
):
    """
    Hybrid finite-bounce version of compute_RB_all.

    RB_all[j] is the reflection seen at the bottom of layer j looking upward,
    but at recursion indices listed in finite_layer we use finite-bounce summation.

    If finite_layer is None or n_bounce is None, this function falls back to
    compute_RB_all (closed-form infinite recursion).
    """
    if finite_layer is None or n_bounce is None:
        return compute_RB_all(n_list, d_list, k0, kp, polarization=polarization)

    finite_layers = np.atleast_1d(finite_layer).astype(int).tolist()
    n_bounces = np.atleast_1d(n_bounce).astype(int).tolist()

    if len(finite_layers) == 0:
        raise ValueError("finite_layer cannot be empty")

    if len(n_bounces) == 1 and len(finite_layers) > 1:
        n_bounces = n_bounces * len(finite_layers)
    elif len(n_bounces) != len(finite_layers):
        raise ValueError("n_bounce must be one value or match finite_layer length")

    finite_map = dict(zip(finite_layers, n_bounces))
    if any(nb < 1 for nb in finite_map.values()):
        raise ValueError("all n_bounce values must be >= 1")

    _, params_up = compute_interface_params_up_down(n_list, d_list, k0, kp, polarization)
    N = len(n_list)
    RB_all = [0.0 + 0.0j] * N
    r_eff = 0.0 + 0.0j

    for L in range(0, N - 1):
        p = params_up[L]
        wp = p["wp"]
        wq = p["wq"]
        x = p["x"]

        if L in finite_map:
            n_bounce_L = finite_map[L]

            y = x * r_eff * x
            r01 = wq / wp
            r10 = -r01

            ratio = r10 * y
            first_internal = (1.0 - r01**2) * y

            total = r01
            term = first_internal
            for _ in range(n_bounce_L):
                total += term
                term *= ratio
            r_eff = total
        else:
            xr = x * r_eff * x
            num = wq + wp * xr
            den = wp + wq * xr
            r_eff = num / den

        RB_all[L + 1] = r_eff

    RB_all[0] = 0.0 + 0.0j
    return RB_all

# ------------------------------------------------------------
# Level 3: same-layer source amplitudes f1, f2 (local)
# ------------------------------------------------------------
def TE_f1yf2y_same_layer(q_list, R_down, R_up, layer_src, z_src, k0):
    """
    Compute TE source amplitudes (f1y, f2y) inside the source layer.
    f1y : downward-propagating TE wave amplitude
    f2y : upward-propagating TE wave amplitude
    """
    q  = q_list[layer_src]
    RF = R_down[layer_src]
    RB = R_up[layer_src]
    ez  = np.exp(+q * k0 * z_src)
    emz = np.exp(-q * k0 * z_src)
    den = 2 * q * k0 * (1 - RF * RB)
    f1y = ( ez  + emz * RB ) / den
    f2y = ( emz + ez  * RF ) / den
    return f1y, f2y


# ------------------------------------------------------------
# Level 4: propagate to another layer
# ------------------------------------------------------------
def propagate_down_TE(f1_src, q_list, R_down, R_up, layer_src, layer_obs, k0, d_list):
    if layer_obs <= layer_src:
        raise ValueError("propagate_down_TE requires layer_obs > layer_src")

    f = f1_src
    for l in range(layer_src, layer_obs):
        d_l = d_list[l] if l < len(d_list) else 0.0
        ql  = q_list[l]
        qlp = q_list[l+1]
        wn = qlp / ql
        wp = (1.0 + wn)/2          # M_l^+
        wq = (1.0 - wn)/2          # M_l^-
        Rnext = R_down[l+1]    # R_{l+1}
        T = 1.0 / (wp + wq * Rnext)       # T_l (paper)
        x = np.exp(-ql * k0 * d_l)        # e^{-q_l d_l}
        f = T * x * f                     # f_{l+1} = T_l e^{-q_l d_l} f_l
    return f


def propagate_down_TE_hybrid_finite(
    f1_src,
    q_list,
    R_down,
    R_up,
    layer_src,
    layer_obs,
    k0,
    d_list,
    finite_layer=None,
    n_bounce=None,
):
    if layer_obs <= layer_src:
        raise ValueError("propagate_down_TE_hybrid_finite requires layer_obs > layer_src")

    if finite_layer is None or n_bounce is None:
        return propagate_down_TE(f1_src, q_list, R_down, R_up, layer_src, layer_obs, k0, d_list)

    finite_layers = np.atleast_1d(finite_layer).astype(int).tolist()
    n_bounces = np.atleast_1d(n_bounce).astype(int).tolist()
    if len(finite_layers) == 0:
        raise ValueError("finite_layer cannot be empty")
    if len(n_bounces) == 1 and len(finite_layers) > 1:
        n_bounces = n_bounces * len(finite_layers)
    elif len(n_bounces) != len(finite_layers):
        raise ValueError("n_bounce must be one value or match finite_layer length")
    finite_map = dict(zip(finite_layers, n_bounces))
    if any(nb < 1 for nb in finite_map.values()):
        raise ValueError("all n_bounce values must be >= 1")

    f = f1_src
    for l in range(layer_src, layer_obs):
        d_l = d_list[l] if l < len(d_list) else 0.0
        ql = q_list[l]
        qlp = q_list[l + 1]
        wn = qlp / ql
        wp = (1.0 + wn) / 2
        wq = (1.0 - wn) / 2
        x = np.exp(-ql * k0 * d_l)
        Rnext = R_down[l + 1]
        L_rf = l + 1  # match RF recursion index convention (interface between layer l and l+1)

        if L_rf in finite_map:
            n_bounce_l = finite_map[L_rf]
            r01 = wq / wp
            r10 = -r01
            ratio = r10 * Rnext

            geom = 1.0 + 0.0j
            term = 1.0 + 0.0j
            for _ in range(n_bounce_l):
                term *= ratio
                geom += term
            T = (1.0 / wp) * geom
        else:
            T = 1.0 / (wp + wq * Rnext)

        f = T * x * f

    return f

def propagate_up_TE(f2_src, q_list, R_down, R_up, layer_src, layer_obs, k0, d_list):  
    if layer_obs >= layer_src:
        raise ValueError("propagate_up_TE requires layer_obs < layer_src")
    
    f = f2_src
    for l in range(layer_src -1, layer_obs -1, -1):
        d_l = d_list[l] if l < len(d_list) else 0.0
        ql   = q_list[l]
        qlp1 = q_list[l + 1]
        x = np.exp(-ql * k0 * d_l)
        wn = ql / qlp1
        mp = (1.0 + wn)/2     # m^+
        mm = (1.0 - wn)/2     # m^-
        r_l = R_up[l]
        # R_down 目前沒用到，但保留接口
        T = 1.0 / (mp + mm * x * r_l * x)
        f = x * T * f
    return f


def propagate_up_TE_hybrid_finite(
    f2_src,
    q_list,
    R_down,
    R_up,
    layer_src,
    layer_obs,
    k0,
    d_list,
    finite_layer=None,
    n_bounce=None,
):
    if layer_obs >= layer_src:
        raise ValueError("propagate_up_TE_hybrid_finite requires layer_obs < layer_src")

    if finite_layer is None or n_bounce is None:
        return propagate_up_TE(f2_src, q_list, R_down, R_up, layer_src, layer_obs, k0, d_list)

    finite_layers = np.atleast_1d(finite_layer).astype(int).tolist()
    n_bounces = np.atleast_1d(n_bounce).astype(int).tolist()
    if len(finite_layers) == 0:
        raise ValueError("finite_layer cannot be empty")
    if len(n_bounces) == 1 and len(finite_layers) > 1:
        n_bounces = n_bounces * len(finite_layers)
    elif len(n_bounces) != len(finite_layers):
        raise ValueError("n_bounce must be one value or match finite_layer length")
    finite_map = dict(zip(finite_layers, n_bounces))
    if any(nb < 1 for nb in finite_map.values()):
        raise ValueError("all n_bounce values must be >= 1")

    f = f2_src
    for l in range(layer_src - 1, layer_obs - 1, -1):
        d_l = d_list[l] if l < len(d_list) else 0.0
        ql = q_list[l]
        qlp1 = q_list[l + 1]
        x = np.exp(-ql * k0 * d_l)
        wn = ql / qlp1
        mp = (1.0 + wn) / 2
        mm = (1.0 - wn) / 2
        r_l = R_up[l]
        y = x * r_l * x

        if l in finite_map:
            n_bounce_l = finite_map[l]
            r01 = mm / mp
            r10 = -r01
            ratio = r10 * y

            geom = 1.0 + 0.0j
            term = 1.0 + 0.0j
            for _ in range(n_bounce_l):
                term *= ratio
                geom += term
            T = (1.0 / mp) * geom
        else:
            T = 1.0 / (mp + mm * y)

        f = x * T * f

    return f


# ------------------------------------------------------------
# Level 5: assemble G_yy
# ------------------------------------------------------------
def gyy_TE(
    n_list,
    d_list,
    layer_src,
    z_src,
    layer_obs,
    z_obs,
    k0,
    kp,
    finite_layer=None,
    n_bounce=None,
):

    q_list = compute_q_list(n_list, k0, kp)
    R_down = compute_RF_all_hybrid_finite(
        n_list,
        d_list,
        k0,
        kp,
        polarization="TE",
        finite_layer=finite_layer,
        n_bounce=n_bounce,
    )
    R_up = compute_RB_all_hybrid_finite(
        n_list,
        d_list,
        k0,
        kp,
        polarization="TE",
        finite_layer=finite_layer,
        n_bounce=n_bounce,
    )
    f1y_src, f2y_src = TE_f1yf2y_same_layer(q_list, R_down, R_up, layer_src, z_src, k0)
    q_obs  = q_list[layer_obs]
    RF_obs = R_down[layer_obs]
    RB_obs = R_up[layer_obs]
    Gyy = 0.0 + 0.0j

    if layer_obs == layer_src:
        q  = q_list[layer_src]
        RF = R_down[layer_src]
        RB = R_up[layer_src]
        direct = (1.0 / (2.0 * q * k0)) * np.exp(-q * k0 * np.abs(z_obs - z_src))
        cavity = ( np.exp(+q * k0 * z_obs) * RF * f1y_src + np.exp(-q * k0 * z_obs) * RB * f2y_src )
        Gyy = direct + cavity

    elif layer_obs > layer_src:
        f1y_at_obs_top = propagate_down_TE_hybrid_finite(
            f1y_src,
            q_list,
            R_down,
            R_up,
            layer_src,
            layer_obs,
            k0,
            d_list,
            finite_layer=finite_layer,
            n_bounce=n_bounce,
        )
        Gyy = ( np.exp(-q_obs * k0 * z_obs) + np.exp(+q_obs * k0 * z_obs) * RF_obs) * f1y_at_obs_top

    else:
        f2y_at_obs_top = propagate_up_TE_hybrid_finite(
            f2y_src,
            q_list,
            R_down,
            R_up,
            layer_src,
            layer_obs,
            k0,
            d_list,
            finite_layer=finite_layer,
            n_bounce=n_bounce,
        )
        Gyy = (np.exp(+q_obs * k0 * z_obs)+ np.exp(-q_obs * k0 * z_obs) * RB_obs) * f2y_at_obs_top

    return Gyy

def dgyy_dzobs_TE(
    n_list,
    d_list,
    layer_src,
    z_src,
    layer_obs,
    z_obs,
    k0,
    kp,
    finite_layer=None,
    n_bounce=None,
    tol: float = 1e-12,
):
    """
    d/dz_obs of Gyy for TE polarization.

    This version raises an error for the same-layer cusp at z_obs == z_src
    (or |z_obs - z_src| < tol), which is appropriate for Poynting-flux
    surface integrals (observation surface should not pass through the source).
    """

    q_list = compute_q_list(n_list, k0, kp)
    R_down = compute_RF_all_hybrid_finite(
        n_list,
        d_list,
        k0,
        kp,
        polarization="TE",
        finite_layer=finite_layer,
        n_bounce=n_bounce,
    )
    R_up = compute_RB_all_hybrid_finite(
        n_list,
        d_list,
        k0,
        kp,
        polarization="TE",
        finite_layer=finite_layer,
        n_bounce=n_bounce,
    )

    f1y_src, f2y_src = TE_f1yf2y_same_layer(q_list, R_down, R_up, layer_src, z_src, k0)

    q_obs  = q_list[layer_obs]
    RF_obs = R_down[layer_obs]
    RB_obs = R_up[layer_obs]

    # -------------------------
    # Case A: same layer
    # -------------------------
    if layer_obs == layer_src:
        q  = q_list[layer_src]
        RF = R_down[layer_src]
        RB = R_up[layer_src]

        a  = q * k0
        dz = (z_obs - z_src)

        if np.abs(dz) < tol:
            raise ValueError(
                "dgyy_dzobs_TE (same-layer): |z_obs - z_src| < tol -> cusp at the source.\n"
                "Move the observation surface away from the source location."
            )

        s = np.sign(dz)  # ±1 for real dz

        # direct = (1/(2 q k0)) * exp(-a*|dz|)
        # ddirect = (1/(2 q k0)) * exp(-a|dz|) * (-a*sign(dz)) = -(1/2)*exp(-a|dz|)*sign(dz)
        ddirect = (-0.5) * np.exp(-a * np.abs(dz)) * s

        # cavity = exp(+a z_obs)*RF*f1y_src + exp(-a z_obs)*RB*f2y_src
        # dcavity = a*( exp(+a z_obs)*RF*f1y_src - exp(-a z_obs)*RB*f2y_src )
        dcavity = a * (
            np.exp(+a * z_obs) * RF * f1y_src
            - np.exp(-a * z_obs) * RB * f2y_src
        )

        return ddirect + dcavity

    # -------------------------
    # Case B: obs below src
    # -------------------------
    if layer_obs > layer_src:
        f1y_at_obs_top = propagate_down_TE_hybrid_finite(
            f1y_src, q_list, R_down, R_up,
            layer_src, layer_obs,
            k0, d_list,
            finite_layer=finite_layer,
            n_bounce=n_bounce,
        )

        a_obs = q_obs * k0
        # dress = exp(-a_obs z_obs) + exp(+a_obs z_obs)*RF_obs
        # ddress = -a_obs exp(-a_obs z_obs) + a_obs exp(+a_obs z_obs)*RF_obs
        ddress = (-a_obs) * np.exp(-a_obs * z_obs) + (a_obs) * np.exp(+a_obs * z_obs) * RF_obs

        return ddress * f1y_at_obs_top

    # -------------------------
    # Case C: obs above src
    # -------------------------
    f2y_at_obs_top = propagate_up_TE_hybrid_finite(
        f2y_src, q_list, R_down, R_up,
        layer_src, layer_obs,
        k0, d_list,
        finite_layer=finite_layer,
        n_bounce=n_bounce,
    )

    a_obs = q_obs * k0
    # dress = exp(+a_obs z_obs) + exp(-a_obs z_obs)*RB_obs
    # ddress = a_obs exp(+a_obs z_obs) - a_obs exp(-a_obs z_obs)*RB_obs
    ddress = (a_obs) * np.exp(+a_obs * z_obs) + (-a_obs) * np.exp(-a_obs * z_obs) * RB_obs

    return ddress * f2y_at_obs_top


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    n_list = [1.0, 1.5, 1.3, 1.0]  # 四層結構
    d_list = [0.0, 2000, 1500]   # 四層結構
    wls = np.linspace(500, 900, 200)
    diff_RF = []
    diff_RB = []

    for pol in ["TE", "TM"]:
        diff_RF = []
        diff_RB = []
        diff_RF_hybrid_off = []
        diff_RF_hybrid_on = []
        diff_RB_hybrid_off = []
        diff_RB_hybrid_on = []

        finite_layer_test = [1, 2]
        n_bounce_test = 20

        for wl in wls:
            k0 = 2*np.pi / wl
            kp = 0.3*k0

            # OLD version
            RF_old = [RF_multilayer(n_list, d_list, pol, k0, kp, j)
                      for j in range(len(n_list))]
            RB_old = [RB_multilayer(n_list, d_list, pol, k0, kp, j)
                      for j in range(len(n_list))]

            # NEW version
            RF_new = compute_RF_all(n_list, d_list, k0, kp, pol)
            RB_new = compute_RB_all(n_list, d_list, k0, kp, pol)

            # NEW hybrid version (finite-bounce OFF -> should match compute_RF_all)
            RF_hybrid_off = compute_RF_all_hybrid_finite(
                n_list, d_list, k0, kp, pol,
                finite_layer=None,
                n_bounce=None,
            )

            # NEW hybrid version (finite-bounce ON)
            RF_hybrid_on = compute_RF_all_hybrid_finite(
                n_list, d_list, k0, kp, pol,
                finite_layer=finite_layer_test,
                n_bounce=n_bounce_test,
            )
            RF_hybrid_ref = [
                RF_multilayer_hybrid_finite(
                    n_list,
                    d_list,
                    pol,
                    k0,
                    kp,
                    j,
                    finite_layer=finite_layer_test,
                    n_bounce=n_bounce_test,
                )
                for j in range(len(n_list))
            ]

            RB_hybrid_off = compute_RB_all_hybrid_finite(
                n_list, d_list, k0, kp, pol,
                finite_layer=None,
                n_bounce=None,
            )
            RB_hybrid_on = compute_RB_all_hybrid_finite(
                n_list, d_list, k0, kp, pol,
                finite_layer=finite_layer_test,
                n_bounce=n_bounce_test,
            )
            RB_hybrid_ref = [
                RB_multilayer_hybrid_finite(
                    n_list,
                    d_list,
                    pol,
                    k0,
                    kp,
                    j,
                    finite_layer=finite_layer_test,
                    n_bounce=n_bounce_test,
                )
                for j in range(len(n_list))
            ]

            diff_RF.append(np.max(np.abs(np.array(RF_old) - np.array(RF_new))))
            diff_RB.append(np.max(np.abs(np.array(RB_old) - np.array(RB_new))))
            diff_RF_hybrid_off.append(np.max(np.abs(np.array(RF_hybrid_off) - np.array(RF_new))))
            diff_RF_hybrid_on.append(np.max(np.abs(np.array(RF_hybrid_on) - np.array(RF_hybrid_ref))))
            diff_RB_hybrid_off.append(np.max(np.abs(np.array(RB_hybrid_off) - np.array(RB_new))))
            diff_RB_hybrid_on.append(np.max(np.abs(np.array(RB_hybrid_on) - np.array(RB_hybrid_ref))))

        print(f"=== polarization: {pol} ===")
        print("max |RF_old - RF_new| =", np.max(diff_RF))
        print("max |RB_old - RB_new| =", np.max(diff_RB))
        print("max |RF_hybrid_off - RF_new| =", np.max(diff_RF_hybrid_off))
        print("max |RF_hybrid_on - RF_multilayer_hybrid_finite| =", np.max(diff_RF_hybrid_on))
        print("max |RB_hybrid_off - RB_new| =", np.max(diff_RB_hybrid_off))
        print("max |RB_hybrid_on - RB_multilayer_hybrid_finite| =", np.max(diff_RB_hybrid_on))
        print()

    print("=== TE finite-propagation convergence check ===")
    n_list_te = [1.0, 1.5, 1.3, 1.0]
    d_list_te = [0.0, 2000, 1500]
    layer_src_te, z_src_te = 1, 300
    layer_obs_te, z_obs_te = 2, 200
    wl_te = 650
    k0_te = 2 * np.pi / wl_te
    kp_te = 0.3 * k0_te
    finite_layer_te = [1, 2]
    bounce_list_te = [1, 2, 5, 10, 20, 40, 80]

    gyy_ref = gyy_TE(
        n_list_te,
        d_list_te,
        layer_src_te,
        z_src_te,
        layer_obs_te,
        z_obs_te,
        k0_te,
        kp_te,
        finite_layer=None,
        n_bounce=None,
    )
    dgyy_ref = dgyy_dzobs_TE(
        n_list_te,
        d_list_te,
        layer_src_te,
        z_src_te,
        layer_obs_te,
        z_obs_te,
        k0_te,
        kp_te,
        finite_layer=None,
        n_bounce=None,
    )

    print(f"reference |gyy|={abs(gyy_ref):.6e}, |dgyy|={abs(dgyy_ref):.6e}")
    print(f"{'n_bounce':>8}  {'|Δgyy|':>12}  {'|Δdgyy|':>12}")
    for nb in bounce_list_te:
        gyy_nb = gyy_TE(
            n_list_te,
            d_list_te,
            layer_src_te,
            z_src_te,
            layer_obs_te,
            z_obs_te,
            k0_te,
            kp_te,
            finite_layer=finite_layer_te,
            n_bounce=nb,
        )
        dgyy_nb = dgyy_dzobs_TE(
            n_list_te,
            d_list_te,
            layer_src_te,
            z_src_te,
            layer_obs_te,
            z_obs_te,
            k0_te,
            kp_te,
            finite_layer=finite_layer_te,
            n_bounce=nb,
        )
        err_gyy = abs(gyy_nb - gyy_ref)
        err_dgyy = abs(dgyy_nb - dgyy_ref)
        print(f"{nb:8d}  {err_gyy:12.3e}  {err_dgyy:12.3e}")
