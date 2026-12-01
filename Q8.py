import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp

# Define constants
Nt = 2
Nr = 2
samples = 2000
SNR_range_dB = np.arange(-20, 20)
SNR_range = 10**(SNR_range_dB/10)

# Start the darn thing
plt.figure()
plt.title(f"Spectral efficiencies for samples = {samples}")

#### Single-stream beamforming (MRT + MRC)
MRTC_cap = np.zeros(len(SNR_range))
for idx, SNR in enumerate(SNR_range):
	running_sum = 0		# running summation of capacity
	for i in range(samples):
		# Construct channel matrix
		H = (np.random.randn(Nr,Nt) + 1j * np.random.randn(Nr, Nt)) / np.sqrt(2)

		# SVD
		# U, S, V = np.linalg.svd(H, full_matrices=False)
		# s1 = S[0][0]

		s1 = np.linalg.norm(H, ord=2)

		running_sum += np.log2(1 + SNR * s1**2)

	MRTC_cap[idx] = running_sum/samples

plt.plot(SNR_range_dB, MRTC_cap, label="MRT + MRC")

#### Spatial multiplexing equal power allocation
equal_cap = np.zeros(len(SNR_range))
for idx, SNR in enumerate(SNR_range):
	running_sum = 0		# running summation of capacity
	for i in range(samples):
		# Construct channel matrix
		H = (np.random.randn(Nr,Nt) + 1j * np.random.randn(Nr, Nt)) / np.sqrt(2)

		# SVD
		S = np.linalg.svd(H, full_matrices=False, compute_uv=False)

		running_sum += np.log2(1 + (SNR * S[0]**2)/Nt) + np.log2(1 + (SNR * S[1]**2)/Nt)

	equal_cap[idx] = running_sum/samples

plt.plot(SNR_range_dB, equal_cap, label="SM, equal power")

#### Spatial multiplexing waterfilling power allocation
water_cap = np.zeros(len(SNR_range))
for idx, SNR in enumerate(SNR_range):
	running_sum = 0		# running summation of capacity
	for i in range(samples):
		# Construct channel matrix
		H = (np.random.randn(Nr,Nt) + 1j * np.random.randn(Nr, Nt)) / np.sqrt(2)

		# SVD
		S = np.linalg.svd(H, full_matrices=False, compute_uv=False)

		# inverse gains
		g = Nt/ (S[:2]**2 * SNR)

		# water filling level
		a = (Nt + np.sum(g)) / 2

		# check if second stream gets power
		if a > g[1]:
			P = a - g
		else:
			P = np.asarray([Nt, 0.0])

		running_sum += np.sum(np.log2(1 + (SNR * P * S[:2]**2) / Nt))

	equal_cap[idx] = running_sum/samples

plt.plot(SNR_range_dB, equal_cap, label="SM, waterfilling")

plt.xlabel("SNR (dB)")
plt.ylabel("Capacity (bps/Hz)")
plt.grid(True)
plt.legend()
plt.show()