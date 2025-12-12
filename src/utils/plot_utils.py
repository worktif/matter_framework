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
    plt.xlabel("e-folds N", fontsize=12)
    plt.ylabel(r"$\delta H / H_{\mathrm{bg}}$ [%]", fontsize=12)
    plt.title("Relative Hubble rate modification from entanglement", fontsize=12)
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
    plt.xlabel("N = ln a (Number of e-folds)", fontsize=12)
    plt.ylabel("d ln rho_ent / dN + 3(1 + w_ent)\nConservation Residual", fontsize=12)
    plt.title("Conservation residual (should be ~0)", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Conservation_Residual.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 9) nbar(k)
    plt.figure()
    plt.plot(res["ks"], res["nbar"])
    plt.xlabel("k", fontsize=12)
    # \bar{n}_k
    plt.ylabel("nbar(k) – Entanglement-Enhanced Occupation", fontsize=12)
    plt.title("Decohered occupancy profile", fontsize=13)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Decoherence_occupancy_profile.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 8) Freeze-out map: N_*(k)
    plt.figure()
    plt.plot(res["ks"], res["N_star"])
    plt.xlabel("k", fontsize=12)
    # N_*(k)
    plt.ylabel("N_* (freeze-out) – Horizon Exit Time", fontsize=12)
    plt.title("Freeze-out e-fold N_* vs k (c_s k = aH)", fontsize=13)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Freeze_out_e_fold_N.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 15) Generalized consistency ratio
    plt.figure()
    plt.plot(res["ks"], res["ratio"])
    plt.xlabel("k", fontsize=12)
    # \frac{r}{-8 n_t}
    plt.ylabel("r / (-8 n_t) – Consistency Ratio", fontsize=12)
    plt.title("Generalized consistency ratio", fontsize=13)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Generalized_consistency_ratio.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 6) z^2(N)
    plt.figure()
    z2 = stability_z2(res["N"], res["a"], res["eps"], P.c_s_scalar)
    plt.plot(res["N"], z2)
    plt.xlabel("N = ln a (Number of e-folds)", fontsize=12)
    # z^2(N), with z \equiv a \sqrt{2\epsilon_H}
    plt.ylabel("z^2 – Mukhanov-Sasaki Variable", fontsize=12)
    plt.title("Stability: z^2 = 2 a^2 epsilon_H / c_s^2", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Mukhanov_Sasaki_Variable.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 17) Ring-down damping factor
    plt.figure()
    plt.plot(res["ks"], res["ring_damp"])
    plt.xlabel("k", fontsize=12)
    # e^{-\Gamma \Delta \eta}
    plt.ylabel("exp(-Gamma Δη) – Damping Factor", fontsize=12)
    plt.title("Ring-down damping factor", fontsize=13)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Ring_down_damping_factor.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 10) P_zeta(k) (with ring-down)
    plt.figure()
    plt.loglog(res["ks"], res["Pz_ring"])
    plt.xlabel("k", fontsize=12)
    # \mathcal{P}_\zeta(k)
    plt.ylabel("P_zeta(k) – Scalar Power Spectrum", fontsize=12)
    plt.title("Scalar power spectrum (with ring-down)", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Scalar_Power_Spectrum.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 18) Check of consistency at pivot (single point marker)
    # (Compute c_s / (1+2 nbar(k)) and compare to ratio)
    plt.figure()
    target = res["P"].c_s_scalar / (1.0 + 2.0 * res["nbar"])
    plt.plot(res["ks"], target)
    plt.xlabel("k", fontsize=12)
    #  \frac{c_s}{1 + 2\bar{n}_k}
    plt.ylabel("c_s / (1 + 2 nbar(k)) – Modified Sound Speed", fontsize=12)
    plt.title("Target curve for generalized consistency", fontsize=13)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Target_curve_for_generalized_consistency.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 12) P_t(k)
    plt.figure()
    plt.loglog(res["ks"], res["Pt"])
    plt.xlabel("k", fontsize=12)
    # \mathcal{P}_t(k)
    plt.ylabel("P_t(k) – Tensor Power Spectrum", fontsize=12)
    plt.title("Tensor power spectrum", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Tensor_Power_Spectrum.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 14) n_t(k)
    plt.figure()
    plt.plot(res["ks"], res["n_t"])
    plt.xlabel("k", fontsize=12)
    # n_t(k) \equiv \frac{d \ln \mathcal{P}_t(k)}{d \ln k}
    plt.ylabel("n_t(k) – Tensor Tilt", fontsize=12)
    plt.title("Tensor tilt n_t", fontsize=13)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_folder_data, f'Tensor_tilt_n_t.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 1) H(N)
    plt.figure()
    plt.plot(res["N"], res["H"])
    plt.xlabel("N = ln a (Number of e-folds)", fontsize=12)
    plt.ylabel("H/H0", fontsize=12)
    plt.title("Hubble rate", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Hubble_rate.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 2) w_ent(N)
    plt.figure()
    plt.plot(res["N"], res["w"])
    plt.xlabel("N = ln a (Number of e-folds)", fontsize=12)
    # w_{\mathrm{ent}}(N)
    plt.ylabel("w_ent(N) – Entanglement Equation of State", fontsize=12)
    plt.title("Entanglement equation of state", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Entanglement_Equation_of_State.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 3) rho_ent(N)/rho_c0
    plt.figure()
    plt.plot(res["N"], res["rho_ent"])
    plt.xlabel("N = ln a (Number of e-folds)", fontsize=12)
    plt.xscale('log')
    # \rho_{\mathrm{ent}}/\rho_{c0}
    plt.ylabel("rho_ent / rho_c0 – Entanglement Energy Density", fontsize=12)
    plt.yscale('log')
    plt.title("Entanglement density (fraction of critical)", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Entanglement_Energy_Density.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 5) epsilon_H(N)
    plt.figure()
    plt.plot(res["N"], res["eps"])
    plt.xlabel("N = ln a (Number of e-folds)", fontsize=12)
    plt.xscale('log')
    #  \epsilon_H \equiv -\frac{\dot{H}}{H^2}
    plt.ylabel("epsilon_H – Hubble Slow-Roll Parameter", fontsize=12)
    plt.title("Hubble slow-roll parameter", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Hubble_Slow_Roll_Parameter.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 7) Conformal time eta(N)
    plt.figure()
    plt.plot(res["N"], res["eta"])
    plt.xlabel("N = ln a (Number of e-folds)", fontsize=12)
    # \eta(N)
    plt.ylabel("eta – Conformal Time", fontsize=12)
    plt.title("Conformal time", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Conformal_Time.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 11) P_zeta(k) (no ring-down)
    plt.figure()
    plt.loglog(res["ks"], res["Pz"])
    plt.xlabel("k", fontsize=12)
    # \bar{n}_k
    plt.ylabel("P_zeta(k) [no ring] – Entanglement-Enhanced Occupation", fontsize=12)
    plt.title("Scalar power spectrum (no ring-down)", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat,
                               f'Post_Act_Occupation_Number_Entanglement-Enhanced Occupation.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 13) r(k)
    plt.figure()
    plt.loglog(res["ks"], res["r"])
    plt.xlabel("k", fontsize=12)
    # r(k) \equiv \frac{\mathcal{P}t(k)}{\mathcal{P}\zeta(k)}
    plt.ylabel("r(k) – Tensor-to-Scalar Ratio", fontsize=12)
    plt.title("Tensor-to-scalar ratio", fontsize=13)
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Tensor_to_Scalar_Ratio.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()

    # 16) n_s - 1
    plt.figure()
    plt.plot(res["ks"], res["n_s_minus_1"])
    plt.xlabel("k", fontsize=12)
    # n_s - 1 \equiv \frac{d \ln \mathcal{P}_\zeta(k)}{d \ln k}
    plt.ylabel("n_s - 1 – Scalar Tilt", fontsize=12)
    plt.title("Scalar tilt (finite-difference)", fontsize=13)
    plt.xscale("log")
    plt.grid(True, which='both', ls='--', alpha=0.6)
    plt.tight_layout()
    output_file = os.path.join(output_extended_folder_dat, f'Scalar_tilt_finite_difference.png')
    plt.savefig(output_file)
    plt.clf()
    plt.close()
