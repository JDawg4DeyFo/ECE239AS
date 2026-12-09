# File: POC.py
# Author: Jacob Dennon
# Date: December 8th, 2026
# Description: Does it work?
import numpy as np
import OFDM
import modulation_classification
import sycnhronization
import parameterization
import channel

################################################################################
def compare_values(truth, estimate, rtol=1e-2, atol=1e-6, title=None, verbose=True):
	"""
	Compare estimated values with ground truths

	Args:
		truth: dict of ground truth values, e.g. {"Nu": 100, "M": 16, ...}
		estimate: dict of estimated values with the same keys
		rtol, atol: tolerances used for float / complex / array comparisons
		title: optional header printed above the table
		verbose: print the comparison table

	Returns:
		results: dict, key -> {"truth", "estimate", "match", "error"}
			match is True/False, or None if either value is unknown (None)
			error is |est - truth| for scalars, MSE for arrays, None otherwise
	"""
	results = {}

	for key in truth:
		t = truth[key]
		e = estimate.get(key, None)
		match = None
		error = None

		if t is None or e is None:
			pass	# ground truth or estimate unavailable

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
	(100, 100, 1/4,  16, 4),	# K not a power of 2: K_hat rounds to 128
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
	(100, 100, 1/4,  16, 4),	# K not a power of 2: K_hat rounds to 128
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
	(100, 100, 1/4,  16, 4),	# K not a power of 2: K_hat rounds to 128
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
				   title=f"Test 2: K={K_c}, CP={CP_c}, sps={sps_c}")

## 

################################################################################