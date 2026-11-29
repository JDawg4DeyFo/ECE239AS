import numpy as np
import matplotlib.pyplot as plt

# all angle arguments in rads

# = f ratio
def get_ula_response(N, az,f):

	i = np.arange(N)

	a = np.exp(-1j *f* np.pi * i * np.sin(az))

	return a

def get_ula_gain(N, w, az,f):
	g = np.zeros(len(az), dtype='complex')
	for idx, az_i in enumerate(az):
		g[idx] = np.sum(np.conj(w) * get_ula_response(N, az_i,f))

	return g

################################################################################
## Part a: Unweighted Sweep
################################################################################
frequencies = np.asarray([-0.01, -0.1, 0, 0.1, 0.01])
frequencies = 1 + frequencies
az = np.linspace(-90, 90, 600)
N = 8
w = np.ones(N)


plt.figure()

for f in frequencies:
	gain = get_ula_gain(N, w, np.deg2rad(az), f)
	plt.polar(np.deg2rad(az), np.abs(gain), label=f"f = {f}")

plt.title("Unwieghted Array Gain ")
plt.legend()

################################################################################
## Part b: Steered Sweep
################################################################################
w = -get_ula_response(N, np.deg2rad(45), 1)

plt.figure()

for f in frequencies:
	gain = get_ula_gain(N, w, np.deg2rad(az), f)
	plt.polar(np.deg2rad(az), np.abs(gain), label=f"f = {f}")

plt.title("Weighted Array Gain ")
plt.legend()




plt.show()