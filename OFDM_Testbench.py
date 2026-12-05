# File: OFDM_Testbench.py
# Author: Jacob Dennon
# Date: November 13th, 2026
# Description: This file will run tests to verify all functions from OFDM.py
# are working correctly.
import OFDM
import numpy as np
import matplotlib.pyplot as plt

################################################################################
## get_subcarrier_indices()
################################################################################




################################################################################
## get_OFDM_symbol()
################################################################################
K = 100
pilot_spacing = 4
CP = 1/4
M = 4
sps = 4
B = 10 # sampling frequency [MHz]

## Test Group 0: Qualitative Plotting
# Just plotting the output of the OFDM symbols
OFDM_Symbol, sequence1 = OFDM.get_OFDM_symbol(K, CP, M, sps=1, pilot_spacing=pilot_spacing, return_sequence=True)
OFDM_Symbol4, sequence4 = OFDM.get_OFDM_symbol(K, CP, M, sps=sps, pilot_spacing=pilot_spacing, return_sequence=True)

time1 = np.linspace(0, (len(OFDM_Symbol)/(B * 1)), len(OFDM_Symbol))
time4 = np.linspace(0, (len(OFDM_Symbol4)/(B * sps)), len(OFDM_Symbol4))

plt.figure()
plt.title("Complex BB OFDM symbol")
plt.plot(time1, OFDM_Symbol, label="sps = 1")
plt.plot(time4, OFDM_Symbol4, label=f'sps = {sps}')
plt.xlabel("t (us)")
plt.ylabel("x[n]")
plt.grid(True)
plt.legend()

## Test Group 0a: Symbol Retrieval
# Now let's test and see if the symbols can be reconstructed from IFT
# Both symbols should give us what we expect
# Working with symbol 4 will be a good exercise in sps
def retrieve_sequence(x_n, K, CP, sps, n_active):
	"""Undo get_OFDM_symbol: drop CP, FFT, undo scaling, keep the K logical bins."""
	N = K * sps
	L = int(round(N * CP))
	X = np.fft.fft(x_n[L:]) / np.sqrt(N)   # undo unitary IFFT
	X = X / np.sqrt(N / n_active)          # undo unit-power normalization
	return np.concatenate((X[:K // 2], X[N - K // 2:]))

idx_data, idx_pilots, _ = OFDM.get_subcarrier_indices(K, pilot_spacing)
n_active = len(idx_data) + len(idx_pilots)

retrieved_sequence1 = retrieve_sequence(OFDM_Symbol, K, CP, 1, n_active)
retrieved_sequence4 = retrieve_sequence(OFDM_Symbol4, K, CP, sps, n_active)

for s, retrieved, generated in [(1, retrieved_sequence1, sequence1),
								(sps, retrieved_sequence4, sequence4)]:
	if np.allclose(retrieved, generated, rtol=0):
		print(f"Retrieved sequence for sps {s} matches generated sequence")
	else:
		print(f"Retrieved sequence for sps {s} does not match generated sequence")
		print("Comparing sequences...")
		for i in range(10):
			print(f"Retrieved: {retrieved[i]:.4g} Generated: {generated[i]:.4g}")

		np.testing.assert_allclose(retrieved, generated, rtol=0, atol=1e-8)

# Now let's qualitativley plot them
frequencies = np.linspace(0, B, K)

plt.figure()
plt.title("Retrieved Symbols")
plt.plot(frequencies, retrieved_sequence1, label = 'sps = 1')
plt.plot(frequencies, retrieved_sequence4, label=f'sps = {sps}')
plt.xlabel('MHz')
plt.ylabel('s[k]')
plt.grid(True)
plt.legend()


################################################################################
## get_OFDM_frame()
################################################################################
## Test Group 0: Qualatative Plotting
# Just seeing if things look good
OFDM_Frame = OFDM.get_OFDM_frame(10, K, CP, M)
time = np.linspace(0, len(OFDM_Frame) / B, len(OFDM_Frame))

plt.figure()
plt.title("Complex BB OFDM Frame")
plt.plot(time, OFDM_Frame.real)
plt.xlabel("t (us)")
plt.ylabel("x[n]")
plt.grid(True)
# plt.legend()

# Lets also plot the Frequency response
OFDM_Frame = OFDM.get_OFDM_frame(10, K, CP, M, sps=4, num_nulls_dc=0, num_nulls_lower=0, num_nulls_upper=0)
OFDM_Frame_FFT = np.fft.fftshift(np.fft.fft(np.pad(OFDM_Frame, len(OFDM_Frame) // 10)))
plt.figure()
plt.title("Frequency Response of OFDM Symbol")
plt.plot(np.abs(OFDM_Frame_FFT))
plt.xlabel("k")
plt.ylabel("X[k]")
plt.grid(True)

plt.show()
