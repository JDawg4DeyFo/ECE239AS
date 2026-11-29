import numpy as np
from Q2 import *

################################################################################
## Part a: Define function
################################################################################
def get_ula_rician_realization(K_dB, N, az):
	# az in rads
	K = np.pow(10, K_dB / 10)
	h_bar = get_ula_response(N, az)

	rng = np.random.default_rng()
	variance = 1.0

	std_dev = np.sqrt(variance / 2)

	h_tilde = rng.normal(0, std_dev, N) + 1j * rng.normal(0, std_dev, N)

	h = np.sqrt(K / (1 + K)) * h_bar + np.sqrt(1/(1 + K)) * h_tilde

	return h, h_bar, h_tilde

################################################################################
## Part b: Realization Weights
################################################################################
N = 16
theta = 30
az_range = np.arange(-180, 180)
K = [-20, 0, 20]

plt.figure()



for idx, k in enumerate(K):
	# draw
	h, h_bar, h_tilde = get_ula_rician_realization(k, N, np.deg2rad(theta))
	
	# SVD and weights
	h_col = h[:, np.newaxis]
	U, s, V = np.linalg.svd(h_col, full_matrices=False)
	u1 = U[:, 0]
	w = u1
	w0 = -h

	gain = get_ula_gain(N, w, np.deg2rad(az_range))
	gain0 = get_ula_gain(N, w0, np.deg2rad(az_range))

	plt.polar(np.deg2rad(az_range), np.abs(gain), label=f"K = {k} dB")
	# plt.polar(np.deg2rad(az_range), np.abs(gain0), label=f"K = {k} dB, ZF")



plt.title("MRC Aray Gain")
plt.legend()
plt.show()


