# File: POC.py
# Author: Jacob Dennon
# Date: December 8th, 2026
# Description: Does it work?
import numpy as np
import OFDM
import modulation_classification
import sycnhronization
import parameterization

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

################################################################################

### test 1: ofdm symbol
# Parameters
N = 100
K = 100
CP = 1/4
M = 16
sps = 4

# Variables for estimation values
Nu_hat = None		# Useful symbol length
Ns_hat = None		# Symbol length
Ncp_hat = None		# Cyclic prefix length
K_hat = None		# Number of subcarriers
sps_hat = None		# Oversampling factor
theta_hat = None	# Symbol timing offset
epsilon_hat = None	# Carrier frequency offset
M_hat = None		# Modulation order
kind_hat = None		# Moudlation type ("psk" or "qam")
H_hat = None		# Channel gain... by frequency bin
L_hat = None		# Channel length


# Build frame
# simple, no pilots, no nulls
frame, info = OFDM.get_OFDM_frame(N, K, CP, M, sps=sps, return_info=True, simple=True)

# Extract ground truth values
Nu = info["fft_len"]
Ns = info["symbol_len"]
Ncp = info["cp_len"]
# K defined
M = info["M"]
kind = info["kind"]
#sps defined
# theta tbd by channel
# epsilon tbd by channel
# channel gain tbd by ... channel
# channel len tbd by channel

# Create info dict of guessed values to pass as arguments for functions
info_hat = {
	"K": None, "sps": None, "fft_len": None, "cp_len": None,
	"symbol_len": None, "M": None, "kind": None,
	"constellation": None,
	"sequences": None,
	"idx_data": None, "idx_pilots": None, "idx_nulls": None,
}

## 1a: perfect channel
# Parameterization
params = parameterization.chaudhari_parameterization(frame)
Nu_hat = params["Nu"]
Ns_hat = params["Ns"]
Ncp_hat = params["Ncp"]
K_hat = params["K"]
sps_hat = params["sps"]

info_hat["K"] = K_hat
info_hat["sps"] = sps_hat
info_hat["fft_len"] = Nu_hat
info_hat["cp_len"] = Ncp_hat
info_hat["symbol_len"] = Ns_hat


# Modulation classification (Gupta)

CP_hat = Ncp_hat / Nu_hat
N_sym_hat = len(frame) // Ns_hat
thresholds = modulation_classification.gupta_calibrate(K_hat, CP_hat, N_sym_hat, snr_db=10000)
M_hat, kind_hat = modulation_classification.gupta_MC(frame, info_hat, thresholds)

# Synchronization
# none needed here.. run anyway to see what we get
theta_hat, L_hat = sycnhronization.chaudhari_sto(frame, Nu_hat, Ns_hat, 50)
epsilon_hat = sycnhronization.chaudhari_cfo(frame, Nu_hat, Ns_hat, 50, theta_hat, L_hat)

# Modulation classification (Wang)

# Compare
truth = {
	"Nu": Nu, "Ns": Ns, "Ncp": Ncp, "K": K, "sps": sps,
	"M": M, "kind": kind,
	"theta": 0, "epsilon": 0.0,		# perfect channel: no STO / CFO
	"L": None, "H": None,
}
estimate = {
	"Nu": Nu_hat, "Ns": Ns_hat, "Ncp": Ncp_hat, "K": K_hat, "sps": sps_hat,
	"M": M_hat, "kind": kind_hat,
	"theta": theta_hat, "epsilon": epsilon_hat,
	"L": L_hat, "H": H_hat,
}
compare_values(truth, estimate, title="Test 1a: perfect channel")

## 1b: AWGN channel

## 1c: multi-tap channel

## 1d: add doppler