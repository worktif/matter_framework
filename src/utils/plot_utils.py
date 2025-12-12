import os
from typing import Dict, Any

from matplotlib import pyplot as plt

from src.modeling.physics_model import CosmologyParams, conservation_residual, stability_z2


def plot_charts(res: Dict[str, Any], out_dir_rel: str = "../experimental_data/plots"):
    """
    Generates and saves a set of scientific plots based on cosmological simulation data.

    This function creates numerous plots, including the Hubble rate, entanglement equation
    of state, entanglement energy density, conservation residuals, Hubble slow-roll
    parameters, Mukhanov-Sasaki variables, conformal time, freeze-out map, decohered
    occupancy profiles, and power spectra. Each plot is built using data from the input
    dictionary and saved to a designated output directory.

    :param res: Data dictionary containing cosmological simulation results, with keys
        such as "N", "H", "w", "rho_ent", "eps", "a", "eta", "ks", "N_star", "nbar",
        "Pz_ring", "Pz", and "Pt". Each key maps to an array or value representing a
        specific computational result.
    :type res: Dict[str, Any]
    :param out_dir_rel: Relative path to the directory where output plot files are stored.
        Default is "../experimental_data/plots".
    :type out_dir_rel: str
    :return: None
    """
    current_dir = os.path.dirname(__file__)
    output_folder_data: str = os.path.join(current_dir, out_dir_rel)
    os.makedirs(output_folder_data, exist_ok=True)
    output_extended_folder_dat = os.path.join(output_folder_data, 'extended')
    os.makedirs(output_extended_folder_dat, exist_ok=True)

    P: CosmologyParams = res["P"]

    # plot_entanglement_eos(result=res, output_folder_data=output_folder_data)
    """Figure: w_ent(N) – entanglement equation of state."""
    N = res["N"]
    w_ent = res["w"]

    """
    Plots the relative modification of the Hubble rate
    δH = (H_ent - H_bg) / H_bg as a function of e-folds N.
    """
    # Relative modification δH = (H_ent - H_bg)/H_bg
    delta_H = (res["H_ent"] - res["H_baseline"]) / res["H_baseline"]
    plt.figure()
    plt.plot(N, delta_H * 100.0)
    plt.axhline(0.0, linestyle="--")
    plt.title("Relative modification of the Hubble rate from the entanglement component", fontsize=12)
    plt.xlabel("Number of e-folds N", fontsize=12)
    plt.ylabel(r"Relative change in Hubble rate [%]", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Relative_Hubble_Modification.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 4) Conservation residual
    plt.figure()
    resid = conservation_residual(res["N"], res["rho_ent"], res["w"])
    plt.plot(res["N"], resid)
    plt.title("Check of entanglement energy–momentum conservation", fontsize=13)
    plt.xlabel("Number of e-folds N (N = ln a)", fontsize=12)
    plt.ylabel("Residual in conservation equation for ρ_ent", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Conservation_Residual.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 9) nbar(k)
    # \bar{n}_k
    plt.figure()
    plt.plot(res["ks"], res["nbar"])
    plt.title("Decohered occupation number profile", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("Entanglement-enhanced occupation number \u0304n_k", fontsize=12)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Decoherence_occupancy_profile.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 8) Freeze-out map: N_*(k)
    # N_*(k)
    plt.figure()
    plt.plot(res["ks"], res["N_star"])
    plt.title("Freeze-out time as a function of scale", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("E-fold at horizon exit N*(k)", fontsize=12)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Freeze_out_e_fold_N.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 15) Generalized consistency ratio
    plt.figure()
    # \frac{r}{-8 n_t}
    plt.plot(res["ks"], res["ratio"])
    plt.title("Generalized tensor–scalar consistency ratio", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("Consistency ratio r / (−8 n_t)", fontsize=12)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Generalized_consistency_ratio.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 6) z^2(N)
    # z^2(N), with z \equiv a \sqrt{2\epsilon_H}
    plt.figure()
    z2 = stability_z2(res["N"], res["a"], res["eps"], P.c_s_scalar)
    plt.plot(res["N"], z2)
    plt.title("Mukhanov–Sasaki stability diagnostic z²(N)", fontsize=13)
    plt.xlabel("N = ln a (Number of e-foldsNumber of e-folds N", fontsize=12)
    plt.ylabel("Mukhanov–Sasaki variable z² = 2 a² ε_H / c_s²", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Mukhanov_Sasaki_Variable.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 17) Ring-down damping factor
    # e^{-\Gamma \Delta \eta}
    plt.figure()
    plt.plot(res["ks"], res["ring_damp"])
    plt.title("Ring-down damping factor", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("Damping factor exp(−Γ Δη)", fontsize=12)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Ring_down_damping_factor.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 10) P_zeta(k) (with ring-down)
    # \mathcal{P}_\zeta(k)
    plt.figure()
    plt.loglog(res["ks"], res["Pz_ring"])
    plt.title("Scalar power spectrum with entanglement-induced ring-down", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("Dimensionless scalar power spectrum P_ζ(k)", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Scalar_Power_Spectrum.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 18) Check of consistency at pivot (single point marker)
    # (Compute c_s / (1+2 nbar(k)) and compare to ratio)
    #  \frac{c_s}{1 + 2\bar{n}_k}
    plt.figure()
    target = res["P"].c_s_scalar / (1.0 + 2.0 * res["nbar"])
    plt.plot(res["ks"], target)
    plt.title("Target curve for generalized consistency", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("Effective sound speed c_s / (1 + 2 \u0304n_k)", fontsize=12)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Target_curve_for_generalized_consistency.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 12) P_t(k)
    # \mathcal{P}_t(k)
    plt.figure()
    plt.loglog(res["ks"], res["Pt"])
    plt.title("Tensor power spectrum", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("Dimensionless tensor power spectrum P_t(k)", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Tensor_Power_Spectrum.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 14) n_t(k)
    # n_t(k) \equiv \frac{d \ln \mathcal{P}_t(k)}{d \ln k}
    plt.figure()
    plt.plot(res["ks"], res["n_t"])
    plt.title("Scale-dependent tensor tilt", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("Tensor tilt n_t(k)", fontsize=12)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Tensor_tilt_n_t.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 1) H(N)
    plt.figure()
    plt.plot(res["N"], res["H"])
    plt.title("Background Hubble rate", fontsize=13)
    plt.xlabel("N = ln a (Number of e-foldsNumber of e-folds N", fontsize=12)
    plt.ylabel("Hubble parameter H(N) / H_0", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Hubble_rate.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 2) w_ent(N)
    # w_{\mathrm{ent}}(N)
    plt.figure()
    plt.plot(res["N"], res["w"])
    plt.title("Equation of state of the entanglement component", fontsize=13)
    plt.xlabel("N = ln a (Number of e-foldsNumber of e-folds N", fontsize=12)
    plt.ylabel("Entanglement equation-of-state parameter w_ent(N)", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Entanglement_Equation_of_State.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 3) rho_ent(N)/rho_c0
    # \rho_{\mathrm{ent}}/\rho_{c0}
    plt.figure()
    plt.plot(res["N"], res["rho_ent"])
    plt.title("Energy density of the entanglement component", fontsize=13)
    plt.xlabel("N = ln a (Number of e-foldsNumber of e-folds N", fontsize=12)
    plt.xscale('log')
    plt.ylabel("Entanglement energy density ρ_ent / ρ_c0 (log scale)", fontsize=12)
    plt.yscale('log')
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Entanglement_Energy_Density.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 5) epsilon_H(N)
    #  \epsilon_H \equiv -\frac{\dot{H}}{H^2}
    plt.figure()
    plt.plot(res["N"], res["eps"])
    plt.title("Hubble slow-roll parameter", fontsize=13)
    plt.xlabel("N = ln a (Number of e-foldsNumber of e-folds N", fontsize=12)
    plt.xscale('log')
    plt.ylabel("Slow-roll parameter ε_H(N)", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Hubble_Slow_Roll_Parameter.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 7) Conformal time eta(N)
    # \eta(N)
    plt.figure()
    plt.plot(res["N"], res["eta"])
    plt.title("Conformal time as a function of N", fontsize=13)
    plt.xlabel("N = ln a (Number of e-foldsNumber of e-folds N", fontsize=12)
    plt.ylabel("Conformal time η(N)", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Conformal_Time.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 11) P_zeta(k) (no ring-down)
    # \bar{n}_k
    plt.figure()
    plt.loglog(res["ks"], res["Pz"])
    plt.title("Scalar power spectrum without ring-down", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("Dimensionless scalar power spectrum P_ζ(k)", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat,
                               f'Post_Act_Occupation_Number_Entanglement-Enhanced Occupation.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 13) r(k)
    # r(k) \equiv \frac{\mathcal{P}t(k)}{\mathcal{P}\zeta(k)}
    plt.figure()
    plt.loglog(res["ks"], res["r"])
    plt.title("Tensor-to-scalar ratio", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("Tensor-to-scalar ratio r(k)", fontsize=12)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Tensor_to_Scalar_Ratio.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()

    # 16) n_s - 1
    # n_s - 1 \equiv \frac{d \ln \mathcal{P}_\zeta(k)}{d \ln k}
    plt.figure()
    plt.plot(res["ks"], res["n_s_minus_1"])
    plt.title("Scale-dependent scalar tilt", fontsize=13)
    plt.xlabel("Comoving wavenumber k [Mpc⁻¹]", fontsize=12)
    plt.ylabel("Scalar tilt n_s(k) − 1", fontsize=12)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Scalar_tilt_finite_difference.png')
    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.clf()
    plt.close()
