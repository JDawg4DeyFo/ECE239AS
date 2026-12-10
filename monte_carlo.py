# File: monte_carlo.py
# Author: Jacob Dennon
# Date: December 9th, 2026
# Description: Getting results for report
import numpy as np
import matplotlib.pyplot as plt
import OFDM
import channel
import sycnhronization
import modulation_classification
import parameterization

################################################################################
def mc_Nu_Ncp_vs_snr(N, K, CP, M, sps, snr_dbs, n_trials=200):
	"""
	Probability of exactly correct Nu and Ncp estimates against SNR, AWGN
	channel. A new random frame and noise realization is drawn every trial.

	Parameters
	----------
	N, K, CP, M, sps
		OFDM frame parameters (see OFDM.get_OFDM_frame)

	snr_dbs
		SNR values in dB

	n_trials
		Trials per SNR

	Returns
	-------
	p_Nu, p_Ncp
		Arrays (len(snr_dbs),): fraction of trials with Nu_hat == Nu and
		Ncp_hat == Ncp
	"""
	p_Nu = np.zeros(len(snr_dbs))
	p_Ncp = np.zeros(len(snr_dbs))

	for s, snr in enumerate(snr_dbs):
		for _ in range(n_trials):
			frame, info = OFDM.get_OFDM_frame(N, K, CP, M, sps=sps,
											  return_info=True, simple=True)
			params = parameterization.chaudhari_parameterization(
				channel.AWGN_channel(frame, snr))
			p_Nu[s] += params["Nu"] == info["fft_len"]
			p_Ncp[s] += params["Ncp"] == info["cp_len"]

	return p_Nu / n_trials, p_Ncp / n_trials

################################################################################
## Sections
################################################################################
def section_1():
	print("Section 1: not implemented yet")

def section_2():
	"""P(correct Nu) and P(correct Ncp) vs SNR, AWGN channel"""
	snr_dbs = np.arange(-10, 21, 2)
	n_trials = 200
	# (N, K, CP, M, sps)
	cases = [
		(50,  128, 1/4, 16, 1),
		(50,  64,  1/8, 4,  2),
		(100, 128, 1/4, 16, 4),
	]

	fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
	for N, K, CP, M, sps in cases:
		p_Nu, p_Ncp = mc_Nu_Ncp_vs_snr(N, K, CP, M, sps, snr_dbs, n_trials)
		label = f"K={K}, CP={CP}, sps={sps}"
		print(f"{label}\n  SNR   : {snr_dbs}\n  P(Nu) : {p_Nu}\n  P(Ncp): {p_Ncp}")
		axes[0].plot(snr_dbs, p_Nu, marker='o', label=label)
		axes[1].plot(snr_dbs, p_Ncp, marker='o', label=label)

	for ax, name in zip(axes, ["$N_u$", "$N_{cp}$"]):
		ax.grid(True)
		ax.set_xlabel("SNR (dB)")
		ax.set_title(f"P(correct {name}), AWGN, {n_trials} trials per SNR")
		ax.set_ylim(-0.05, 1.05)
	axes[0].set_ylabel("Probability of correct estimate")
	axes[1].legend()

def section_3():
	"""Chaudhari 2D timing function G(r1, r2) for one channel realization"""
	N, K, CP, M, sps = 50, 64, 1/4, 16, 1
	sto, eps, snr = 50, 0.4, 10

	frame, info = OFDM.get_OFDM_frame(N, K, CP, M, sps=sps, return_info=True,
									  simple=True)
	Nu, Ns, Ncp = info["fft_len"], info["symbol_len"], info["cp_len"]
	rx, h = channel.full_channel(frame, Nu, taps=5, maxdelay=Ncp // 4, sto=sto,
								 eps=eps, snr_db=snr, return_taps=True)
	L_true = len(h) - 1		# last tap delay = ISI-affected CP samples

	M_sync = (len(rx) - Nu) // Ns
	theta_h, L_h, G = sycnhronization.chaudhari_sto(rx, Nu, Ns, M_sync, return_G=True)
	print(f"STO: estimate {theta_h}, truth {sto % Ns}   "
		  f"L: estimate {L_h}, truth {L_true}")

	# G is (Ns, Ncp): rows r1 = CP start (STO), columns r2 = channel length
	fig, ax = plt.subplots(figsize=(10, 4))
	im = ax.imshow(G.T, origin="lower", aspect="auto", cmap="Blues",
				   extent=(-0.5, Ns - 0.5, -0.5, Ncp - 0.5))
	fig.colorbar(im, ax=ax, label="$G(r_1, r_2)$")
	ax.plot(sto % Ns, L_true, "o", ms=10, mfc="none", mec="black", mew=2,
			label=f"truth ({sto % Ns}, {L_true})")
	ax.plot(theta_h, L_h, "x", ms=10, color="tab:red", mew=2,
			label=f"argmax ({theta_h}, {L_h})")
	ax.set_xlabel("$r_1$: CP start / STO (samples)")
	ax.set_ylabel("$r_2$: channel length $L$ (samples)")
	ax.set_title(f"Chaudhari timing function, one realization: K={K}, CP={CP}, "
				 f"sps={sps}, sto={sto}, eps={eps}, SNR={snr} dB, 5 taps")
	ax.legend(loc="upper right")

def section_4():
	print("Section 4: not implemented yet")

def section_5():
	print("Section 5: not implemented yet")

SECTIONS = {1: section_1, 2: section_2, 3: section_3, 4: section_4, 5: section_5}

################################################################################
## Main: choose sections from the command line
##   python monte_carlo.py          -> run every section
##   python monte_carlo.py 2        -> run section 2
##   python monte_carlo.py 2 4      -> run sections 2 and 4
################################################################################
if __name__ == "__main__":
	import argparse
	parser = argparse.ArgumentParser(description="Monte Carlo tests for the report")
	parser.add_argument("sections", nargs="*", type=int, choices=sorted(SECTIONS),
						help="sections to run (default: all)")
	args = parser.parse_args()

	for s in args.sections or sorted(SECTIONS):
		print(f"\n===== Section {s} =====")
		SECTIONS[s]()

	plt.show()	# figures from every section that ran
