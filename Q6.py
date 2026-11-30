import numpy as np
import matplotlib.pyplot as plt

################################################################################
## Part a: Define function
################################################################################
def get_near_field_ula_response(N, az, d):
	a = np.zeros(N, dtype='complex')
	for i in range(N):
		delta_d = np.sqrt((d * np.cos(az) - i /2)**2 + (d * np.sin(az)**2)) - d
		a[i] = np.exp(-1j * np.pi * 2 * delta_d)
	return a

def get_near_field_ula_gain(N, w, az, d):
	g = np.zeros(len(az), dtype='complex')
	for idx, az_i in enumerate(az):
		g[idx] = np.sum(np.conj(w) * get_near_field_ula_response(N, az_i, d))

	return g

def get_ula_response(N, az):

	i = np.arange(N)

	a = np.exp(-1j * np.pi * i * np.sin(az))

	return a

################################################################################
## Part b: Array Gain
################################################################################
N = 8
az = np.linspace(-90, 90, 200)
distances = np.asarray([0.05, 0.1, 0.25, 1, 10])
distances = distances *N**2 / 2
w = np.ones(N)

fig1, ax1 = plt.subplots()
fig2, ax2 = plt.subplots(subplot_kw={'projection':'polar'})

for d in distances:
	gain = get_near_field_ula_gain(N, w, np.deg2rad(az), d)
	ax1.plot(az, np.abs(gain), label=f"d = {d}")
	ax2.plot(np.deg2rad(az), np.abs(gain), label=f"d = {d}")


ax1.set_title("Unweighted Near Field Gain")
ax1.set_xlabel("Azimuth")
ax1.set_ylabel("Gain dB")
ax1.legend()

ax2.legend()
ax2.set_title("Unweighted Near Field Gain")


################################################################################
## Part c: Steered Array Gain
################################################################################
N = 8
az = np.linspace(-90, 90, 200)
distances = np.asarray([0.05, 0.1, 0.25, 1, 10])
distances = distances *N**2 / 2
w = -get_ula_response(N, np.deg2rad(45))

fig3, ax3 = plt.subplots()
fig4, ax4 = plt.subplots(subplot_kw={'projection':'polar'})

for d in distances:
	gain = get_near_field_ula_gain(N, w, np.deg2rad(az), d)
	ax3.plot(az, np.abs(gain), label=f"d = {d}")
	ax4.plot(np.deg2rad(az), np.abs(gain), label=f"d = {d}")


ax3.set_title("Steered Near Field Gain")
ax3.set_xlabel("Azimuth")
ax3.set_ylabel("Gain dB")
ax3.legend()

ax4.legend()
ax4.set_title("Steered Near Field Gain")

plt.show()