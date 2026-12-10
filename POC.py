# File: POC.py
# Author: Jacob Dennon
# Date: December 8th, 2026
# Description: Does it work?
import numpy as np
import matplotlib.pyplot as plt
import OFDM
import modulation_classification
import sycnhronization
import parameterization
import channel

################################################################################
def compare_values(truth, estimate, rtol=1e-2, atol=1e-6, title=None, verbose=True,
				   sync=False):
	"""
	Compare estimated values with ground truths

	Args:
		truth: dict of ground truth values, e.g. {"Nu": 100, "M": 16, ...}
		estimate: dict of estimated values with the same keys
		rtol, atol: tolerances used for float / complex / array comparisons
		title: optional header printed above the table
		verbose: print the comparison table
		sync: check CFO and STO. Pass True or a dict to specify Ns, Sto
		tolerance, or cfo_tolerance: {"Ns": #, "sto_tol": #, "cfo_tol":#}

	Returns:
		results: dict, key -> {"truth", "estimate", "match", "error"}
			match is True/False, or None if either value is unknown (None)
			error is |est - truth| for scalars, MSE for arrays, None otherwise
	"""
	results = {}

	sync_opts = {"Ns": truth.get("Ns"), "sto_tol": 0, "cfo_tol": 1e-2}
	if isinstance(sync, dict):
		sync_opts.update(sync)
	sync = bool(sync) or isinstance(sync, dict)

	for key in truth:
		t = truth[key]
		e = estimate.get(key, None)
		match = None
		error = None

		if t is None or e is None:
			pass	# ground truth or estimate unavailable

		elif sync and key == "STO":
			Ns = sync_opts["Ns"]
			error = abs(int(e) - int(t))
			if Ns is not None:
				error %= int(Ns)
				error = min(error, int(Ns) - error)
			match = error <= sync_opts["sto_tol"]

		elif sync and key == "CFO":
			d = float(e) - float(t)
			error = abs((d + 0.5) % 1.0 - 0.5)
			match = error <= sync_opts["cfo_tol"]

		elif isinstance(t, str) or isinstance(e, str):
			match = str(t).lower() == str(e).lower()

		elif np.ndim(t) > 0 or np.ndim(e) > 0:
			t_arr = np.asarray(t)
			e_arr = np.asarray(e)
			if t_arr.shape != e_arr.shape:
				match = False
			else:
				error = float(np.mean(np.abs(e_arr - t_arr) ** 2))
				match = bool(np.allclose(e_arr, t_arr, rtol=rtol, atol=atol))

		elif np.issubdtype(type(t), np.integer) and np.issubdtype(type(e), np.integer):
			error = abs(int(e) - int(t))
			match = error == 0

		else:
			error = float(np.abs(e - t))
			match = bool(np.isclose(e, t, rtol=rtol, atol=atol))

		results[key] = {"truth": t, "estimate": e, "match": match, "error": error}

	if verbose:
		def fmt(v):
			if v is None:
				return "-"
			if np.ndim(v) > 0:
				return f"array{np.shape(v)}"
			if isinstance(v, (float, np.floating)):
				return f"{v:.4g}"
			if isinstance(v, (complex, np.complexfloating)):
				return f"{v:.3g}"
			return str(v)

		status = {True: "PASS", False: "FAIL", None: "N/A"}
		if title is not None:
			print(f"\n=== {title} ===")
		print(f"{'param':<10}{'truth':>14}{'estimate':>14}{'error':>12}  result")
		print("-" * 58)
		for key, r in results.items():
			print(f"{key:<10}{fmt(r['truth']):>14}{fmt(r['estimate']):>14}"
				  f"{fmt(r['error']):>12}  {status[r['match']]}")
		n_checked = sum(r["match"] is not None for r in results.values())
		n_pass = sum(r["match"] is True for r in results.values())
		print(f"{n_pass}/{n_checked} checked parameters match")

	return results

################################################################################

### test 0: parameterization sweep (perfect channel)
print(f"\nStarting Test 0: Parameterization sweep over perfect channel\n")
# (N, K, CP, M, sps)
param_cases = [
	(100, 128, 1/4,  16, 4),
	(50,  64,  1/8,  4,  2),
	(50,  128, 1/4,  16, 1),
	(50,  256, 1/16, 4,  4),	# long symbols: Nu_hat currently fails
]

for N_c, K_c, CP_c, M_c, sps_c in param_cases:
	frame_c, info_c = OFDM.get_OFDM_frame(N_c, K_c, CP_c, M_c, sps=sps_c,
										  return_info=True, simple=True)
	params_c = parameterization.chaudhari_parameterization(frame_c)
	truth_c = {
		"Nu": info_c["fft_len"], "Ns": info_c["symbol_len"],
		"Ncp": info_c["cp_len"], "K": K_c, "sps": sps_c,
	}
	compare_values(truth_c, params_c,
				   title=f"Test 0: K={K_c}, CP={CP_c}, sps={sps_c}")

### test 1: parameterization sweep (AWGN channel)
print(f"\nStarting Test 1: Parameterization sweep over AWGN channel\n")

# (N, K, CP, M, sps)
param_cases = [
	(100, 128, 1/4,  16, 4),
	(50,  64,  1/8,  4,  2),
	(50,  128, 1/4,  16, 1),
	(50,  256, 1/16, 4,  4),	# long symbols: Nu_hat currently fails
]

for N_c, K_c, CP_c, M_c, sps_c in param_cases:
	frame_c, info_c = OFDM.get_OFDM_frame(N_c, K_c, CP_c, M_c, sps=sps_c,
										  return_info=True, simple=True)

	frame_c = channel.AWGN_channel(frame_c, 10)
	
	params_c = parameterization.chaudhari_parameterization(frame_c)
	truth_c = {
		"Nu": info_c["fft_len"], "Ns": info_c["symbol_len"],
		"Ncp": info_c["cp_len"], "K": K_c, "sps": sps_c,
	}
	compare_values(truth_c, params_c,
				   title=f"Test 1: K={K_c}, CP={CP_c}, sps={sps_c}, snr=10 dB")

### test 2: parameterization sweep (noisy multi-tap channel)
print(f"\nStarting Test 2: Parameterization sweep over noisy multi-tap channel\n")
# (N, K, CP, M, sps)
param_cases = [
	(100, 128, 1/4,  16, 4),
	(50,  64,  1/8,  4,  2),
	(50,  128, 1/4,  16, 1),
	(50,  256, 1/16, 4,  4),	# long symbols: Nu_hat currently fails
]

for N_c, K_c, CP_c, M_c, sps_c in param_cases:
	frame_c, info_c = OFDM.get_OFDM_frame(N_c, K_c, CP_c, M_c, sps=sps_c,
										  return_info=True, simple=True)

	frame_c = channel.full_channel(frame_c, info_c["fft_len"], snr_db=10, taps = 5, maxdelay=info_c["cp_len"]//4)
	
	params_c = parameterization.chaudhari_parameterization(frame_c)
	truth_c = {
		"Nu": info_c["fft_len"], "Ns": info_c["symbol_len"],
		"Ncp": info_c["cp_len"], "K": K_c, "sps": sps_c,
	}
	compare_values(truth_c, params_c,
				   title=f"Test 2: K={K_c}, CP={CP_c}, sps={sps_c}", sync=True)

## 

### test 3: parameterization sweep with full channel impairments
print(f"\nStarting Test 3: Parameterization + sync over channel with full impairments\n")
# (N, K, CP, M, sps)
param_cases = [
	(100, 128, 1/4,  16, 4),
	(50,  64,  1/8,  4,  2),
	(50,  128, 1/4,  16, 1),
	(50,  256, 1/16, 4,  4),	# long symbols: Nu_hat currently fails
]
sto_c, eps_c = 100, 0.4

for N_c, K_c, CP_c, M_c, sps_c in param_cases:
	frame_c, info_c = OFDM.get_OFDM_frame(N_c, K_c, CP_c, M_c, sps=sps_c,
										  return_info=True, simple=True)

	frame_c = channel.full_channel(frame_c, info_c["fft_len"], snr_db=10, taps=5,
								   maxdelay=info_c["cp_len"]//4, sto=sto_c, eps=eps_c)

	# Blind pipeline: sync uses the estimated Nu, Ns, not the true ones
	params_c = parameterization.chaudhari_parameterization(frame_c)
	Nu_h, Ns_h = int(params_c["Nu"]), int(params_c["Ns"])
	M_sync = (len(frame_c) - Nu_h) // Ns_h	# as many symbols as the frame holds
	if Ns_h > Nu_h and M_sync > 0:
		theta_h, L_h = sycnhronization.chaudhari_sto(frame_c, Nu_h, Ns_h, M_sync)
		params_c["STO"] = theta_h
		params_c["CFO"] = sycnhronization.chaudhari_cfo(frame_c, Nu_h, Ns_h, M_sync, theta_h, L_h)
	# else: Nu/Ns estimates can't form a valid symbol, STO/CFO reported as N/A

	truth_c = {
		"Nu": info_c["fft_len"], "Ns": info_c["symbol_len"],
		"Ncp": info_c["cp_len"], "K": K_c, "sps": sps_c,
		"STO": sto_c, "CFO": eps_c,
	}
	compare_values(truth_c, params_c, sync=True,
				   title=f"Test 3: K={K_c}, CP={CP_c}, sps={sps_c}, sto={sto_c}, eps={eps_c}")

##

### test 4: constellation reconstruction over channel with full impairments
print(f"\nStarting Test 4: Constellation reconstruction over channel with full impairments\n")
# Nu, Ns and the pilot layout are taken as known here, so this tests sync +
# equalization on their own, separately from parameterization (Tests 0-3).
# (N, K, CP, M, sps)
recon_cases = [
	(50, 64,  1/4, 16, 1),
	(50, 128, 1/8, 4,  2),
]
sto_c, eps_c, snr_c = 50, 0.4, 25	# keep sto < Ns: no frame-start detection here

for N_c, K_c, CP_c, M_c, sps_c in recon_cases:
	frame_c, info_c = OFDM.get_OFDM_frame(N_c, K_c, CP_c, M_c, sps=sps_c,
										  return_info=True)	# pilots + nulls
	Nu, Ns, Ncp = info_c["fft_len"], info_c["symbol_len"], info_c["cp_len"]
	rx_c = channel.full_channel(frame_c, Nu, snr_db=snr_c, taps=5,
								maxdelay=Ncp//4, sto=sto_c, eps=eps_c)

	## STO / CFO estimation and CFO correction
	M_sync = (len(rx_c) - Nu) // Ns
	theta_h, L_h = sycnhronization.chaudhari_sto(rx_c, Nu, Ns, M_sync)
	eps_h = sycnhronization.chaudhari_cfo(rx_c, Nu, Ns, M_sync, theta_h, L_h)
	rx_c = rx_c * np.exp(-2j * np.pi * eps_h * np.arange(len(rx_c)) / Nu)
	print(f"K={K_c}: STO {theta_h} (truth {sto_c}), CFO {eps_h:.4f} (truth {eps_c})")

	## Remove CP and FFT
	# Start each FFT window halfway into the CP (ISI-free, tolerates small timing
	# errors), then roll it back so the window looks like it started at the CP end
	backoff = Ncp // 2
	n_sym = min(N_c, (len(rx_c) - theta_h - Ns) // Ns + 1)
	starts = theta_h + Ncp - backoff + Ns * np.arange(n_sym)
	Y = np.array([np.fft.fft(np.roll(rx_c[s:s + Nu], -backoff)) for s in starts])
	Y = np.concatenate((Y[:, :K_c // 2], Y[:, Nu - K_c // 2:]), axis=1)	# K logical bins

	## Channel estimation from pilots (least squares per pilot, per OFDM symbol)
	idx_p, idx_d = info_c["idx_pilots"], info_c["idx_data"]
	pilots_c = info_c["sequences"][0, idx_p]		# fixed pilots, same every symbol
	H_p = Y[:, idx_p] / pilots_c

	## Single tap EQ (one complex gain for the whole frame, as in Lab 5)
	h_hat = np.sum(np.conj(pilots_c) * Y[:, idx_p]) / (n_sym * np.sum(np.abs(pilots_c) ** 2))
	single_tap = Y[:, idx_d] / h_hat

	## Per-subcarrier EQ (pilot estimates linearly interpolated across frequency)
	freq = lambda b: np.where(b < K_c // 2, b, b - K_c)	# FFT bin -> signed frequency
	order = np.argsort(freq(idx_p))
	f_p, f_d = freq(idx_p)[order], freq(idx_d)
	H_d = np.array([np.interp(f_d, f_p, h.real) + 1j * np.interp(f_d, f_p, h.imag)
					for h in H_p[:, order]])
	per_sub = Y[:, idx_d] / H_d

	## ML detection and SER
	constellation_values = np.asarray(list(info_c["constellation"].values()))
	truth_data = info_c["sequences"][:n_sym, idx_d].ravel()

	fig, axes = plt.subplots(1, 2, figsize=(11, 5))
	for ax, eq, name in [(axes[0], single_tap, "Single Tap EQ"),
						 (axes[1], per_sub, "Per-Subcarrier EQ")]:
		eq = eq.ravel()
		guess = constellation_values[np.argmin(
			np.abs(eq[:, None] - constellation_values[None, :]), axis=1)]
		SER = np.mean(guess != truth_data)
		print(f"    {name}: SER = {SER:.4f}")

		ax.scatter(np.real(eq), np.imag(eq), color='red', s=4, label='RX')
		ax.scatter(np.real(constellation_values), np.imag(constellation_values), label='truth')
		ax.axhline(0, color='black', linewidth=1)
		ax.axvline(0, color='black', linewidth=1)
		ax.set_xlabel("Real")
		ax.set_ylabel("Imaginary")
		ax.legend()
		ax.set_title(f"Data Symbols After {name}, SER: {SER:.4f}")
	lim = 1.5 * np.max(np.abs(constellation_values))
	for ax in axes:
		ax.set_xlim(-lim, lim)
		ax.set_ylim(-lim, lim)
		ax.set_aspect('equal')
	fig.suptitle(f"Test 4: K={K_c}, CP={CP_c}, M={M_c}, sps={sps_c}, "
				 f"sto={sto_c}, eps={eps_c}, SNR={snr_c} dB")

##

### test 5: modulation classification, Wang vs Gupta, over full channel
print(f"\nStarting Test 5: Modulation classification (Wang vs Gupta) over full channel\n")
# Both classifiers get the same candidates (Gupta's three classes). Wang gets
# the frame after Chaudhari STO/CFO correction (it needs a symbol-aligned
# frame); Gupta gets the raw received frame (it is designed to work without
# synchronization), with thresholds calibrated under the same channel.
N_c, K_c, CP_c, sps_c = 50, 64, 1/4, 1
sto_c, eps_c = 50, 0.4						# keep sto < Ns
classes = [("qam", 2), ("qam", 4), ("qam", 16)]	# BPSK, QPSK, 16-QAM
names = {2: "BPSK", 4: "QPSK", 16: "16-QAM"}
n_trials = 10

for snr_c in [20, 10]:
	_, info_c = OFDM.get_OFDM_frame(1, K_c, CP_c, 4, sps=sps_c, return_info=True)
	Nu, Ns, Ncp = info_c["fft_len"], info_c["symbol_len"], info_c["cp_len"]
	impair = lambda x, rng=None: channel.full_channel(x, Nu, taps=5, maxdelay=Ncp//4,
													 sto=sto_c, eps=eps_c)
	thresholds = modulation_classification.gupta_calibrate(
		K_c, CP_c, N_c, snr_db=snr_c, channel=impair, n_trials=50, sps=sps_c)

	print(f"=== Test 5: K={K_c}, CP={CP_c}, sps={sps_c}, sto={sto_c}, "
		  f"eps={eps_c}, SNR={snr_c} dB ({n_trials} frames per class) ===")
	print(f"{'truth':<10}{'Wang correct':>14}{'Gupta correct':>15}")
	print("-" * 39)
	for kind_c, M_c in classes:
		wang_ok = gupta_ok = 0
		for t in range(n_trials):
			frame_c, info_c = OFDM.get_OFDM_frame(N_c, K_c, CP_c, M_c, kind=kind_c,
												  sps=sps_c, return_info=True)
			rx_c = channel.AWGN_channel(impair(frame_c), snr_c)

			## Wang: Chaudhari STO/CFO correction, then classify
			M_sync = (len(rx_c) - Nu) // Ns
			theta_h, L_h = sycnhronization.chaudhari_sto(rx_c, Nu, Ns, M_sync)
			eps_h = sycnhronization.chaudhari_cfo(rx_c, Nu, Ns, M_sync, theta_h, L_h)
			synced = rx_c * np.exp(-2j * np.pi * eps_h * np.arange(len(rx_c)) / Nu)
			synced = synced[theta_h:]
			M_w, _ = modulation_classification.wang_MC(
				synced, info_c, len(synced) // Ns,
				qam_orders=(4, 16), psk_orders=(2, 4))	# psk M=2 is BPSK
			wang_ok += M_w == M_c

			## Gupta: raw received frame
			M_g, _ = modulation_classification.gupta_MC(
				rx_c, info_c, thresholds, sigma_2=10 ** (-snr_c / 10))
			gupta_ok += M_g == M_c

		print(f"{names[M_c]:<10}{wang_ok:>10}/{n_trials:<3}{gupta_ok:>11}/{n_trials:<3}")
	print()

################################################################################

plt.show()