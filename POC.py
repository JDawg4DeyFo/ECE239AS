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

def compare_values():
	"""
	Compare estimated values with ground truths
	"""

	return 0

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

# Modulation classification (Gupta)
CP_hat = Ncp_hat / Nu_hat
N_sym_hat = len(frame) // Ns_hat
thresholds = modulation_classification.gupta_calibrate(K_hat, CP_hat, N_sym_hat, snr_db=10000)
M_hat, kind_hat = modulation_classification.gupta_MC(frame, info_hat, thresholds)

# Synchronization
# none needed here.. run anyway to see what we get
theta_hat, L_hat = sycnhronization.chaudhari_sto(frame, Nu_hat, Ns_hat, 100)
epsilon_hat = sycnhronization.chaudhari_cfo(frame, Nu_hat, Ns_hat, 100, theta_hat, L_hat)

# Modulation classification (Wang)

## 1b: AWGN channel

## 1c: multi-tap channel

## 1d: add doppler