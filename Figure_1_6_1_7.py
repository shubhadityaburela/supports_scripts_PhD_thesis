import os
import sys

import h5py
import numpy as np
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.fft import fft, fftfreq
from scipy.signal import savgol_filter

sys.path.append('./sPOD/lib/')

from sPOD_tools import shifted_rPCA, shifted_POD_nl, shifted_POD, give_interpolation_error, build_all_frames
from transforms import transforms


class data_luminosity:
    def __init__(self, matlab_file) -> None:
        self.angRes: float = matlab_file['angRes'][0, 0]  # Angular resolution (d\theta)
        self.distDelta: float = matlab_file['distDelta'][0, 0]
        self.dt: float = matlab_file['dt'][0, 0]  # Step size in time
        self.fs: int = int(matlab_file['fs'][0, 0])  # Frames per second
        self.lumPerc: float = matlab_file['lumPerc'][0, 0]
        self.lumTreshold: float = matlab_file['lumTreshold'][0, 0]
        self.m: int = int(matlab_file['m'][0, 0])  # Number of time steps
        self.nSpecific: int = matlab_file['nSpecific'][0, 0]
        self.ppmm: int = matlab_file['ppmm'][0, 0]
        self.RA: float = matlab_file['RA'][0, 0]  # Outer annulus radius
        self.radRes: float = matlab_file['radRes'][0, 0]
        self.RI: float = matlab_file['RI'][0, 0]  # Inner annulus radius
        self.rM: float = matlab_file['rM'][0, 0]
        self.rot: float = matlab_file['rot'][0, 0]
        self.xN: int = matlab_file['xN'][0, 0]  # Number of Cartesian points in x-direction
        self.yN: int = matlab_file['yN'][0, 0]  # Number of Cartesian points in y-direction

        self.annCartMat: np.ndarray = np.asarray(matlab_file['annCartMat'][()])  # Luminosity value in Cartesian grid
        self.annTreshMask: np.ndarray = np.asarray(matlab_file['annTreshMask'][()])  # Threshold masking in Cartesian grid
        self.annCartCropMat: np.ndarray = np.asarray(matlab_file['annCartCropMat'][()])  # Cropped Luminosity value in Cartesian grid
        self.annPolMat: np.ndarray = np.asarray(matlab_file['annPolMat'][()])  # Luminosity value in polar grid
        self.annPolMask: np.ndarray = np.asarray(matlab_file['annPolMask'][()])  # Masking array in the polar grid
        self.annPolCropMat: np.ndarray = np.asarray(matlab_file['annPolCropMat'][()])  # Cropped Luminosity value in polar grid

        self.delta: np.ndarray = np.asarray(matlab_file['delta'][()])
        self.dist: np.ndarray = np.asarray(matlab_file['dist'][()])

        self.lumCenter: np.ndarray = np.asarray(matlab_file['lumCenter'][()])  # Luminosity values in the polar grid across the theta domain at the center of the annulus
        self.lumInt: np.ndarray = np.asarray(matlab_file['lumInt'][()])
        self.lumMax: np.ndarray = np.asarray(matlab_file['lumMax'][()])  # Maximum luminosity value in the entire polar grid per time step
        self.lumProbeAmpMat: np.ndarray = np.asarray(matlab_file['lumProbeAmpMat'][()])
        self.lumProbeFreqMat: np.ndarray = np.asarray(matlab_file['lumProbeFreqMat'][()])


        self.meanArea: np.ndarray = np.asarray(matlab_file['meanArea'][()])
        self.meanDens: np.ndarray = np.asarray(matlab_file['meanDens'][()])
        self.meanDensMat: np.ndarray = np.asarray(matlab_file['meanDensMat'][()])
        self.r: np.ndarray = np.asarray(matlab_file['r'][()])
        self.R: np.ndarray = np.asarray(matlab_file['R'][()])
        self.stdArea: np.ndarray = np.asarray(matlab_file['stdArea'][()])
        self.stdDelta: np.ndarray = np.asarray(matlab_file['stdDelta'][()])
        self.stdDens: np.ndarray = np.asarray(matlab_file['stdDens'][()])
        self.theta: np.ndarray = np.asarray(matlab_file['theta'][()])
        self.X: np.ndarray = np.asarray(matlab_file['X'][()])  # X coordinates of the Cartesian grid
        self.Y: np.ndarray = np.asarray(matlab_file['Y'][()])  # Y coordinates of the Cartesian grid
        self.Xtilde: np.ndarray = np.asarray(matlab_file['Xtilde'][()])  # R coordinates of the polar grid
        self.Ytilde: np.ndarray = np.asarray(matlab_file['Ytilde'][()])  # \theta coordinates of the polar grid
        self.xx: np.ndarray = np.asarray(matlab_file['xx'][()])
        self.yy: np.ndarray = np.asarray(matlab_file['yy'][()])


def plot_luminosity_1d(luminosity, time_window_length):
    fig = plt.figure(figsize=(5, 5))
    ax1 = fig.add_subplot(111)
    im1 = ax1.pcolormesh(luminosity[:, :time_window_length].T, cmap='hot')
    ax1.axis('off')
    ax1.axis('auto')
    ax1.set_title(r"Luminosity")
    divider = make_axes_locatable(ax1)
    cax = divider.append_axes('right', size='10%', pad=0.08)
    fig.colorbar(im1, cax=cax, orientation='vertical')
    fig.supylabel(r"$t$")
    fig.supxlabel(r"$\theta$")
    fig.savefig("Figure_1_6" + ".png", dpi=200, transparent=True, bbox_inches="tight")
    plt.close(fig)


def fft_luminosity(luminosity, theta, theta_pos):
    theta_pos_rad = np.deg2rad(theta_pos)
    theta_pos_rad_idx = np.argmin(np.abs(theta - theta_pos_rad))
    luminosity_per_theta = luminosity[theta_pos_rad_idx, :]

    return fft(luminosity_per_theta)


def read_matlab(dir, variable, name):
    return h5py.File(os.path.join(dir, variable, name), 'r')


def sPOD_1D(Q, theta, t, L_thet, Ntheta, shifts_left, shifts_right, trim_first_few,
            time_window_length, alpha, beta, lamda, gamma, tau, eta, omega, nmodes,
            spod_iter):

    # Trim the data according to the time_window_length
    Q_trim = Q[:, trim_first_few:time_window_length].copy()
    t_trim = t[trim_first_few:time_window_length].copy()
    Nt = time_window_length - trim_first_few
    shifts_left_trim = shifts_left[trim_first_few:time_window_length].copy()
    shifts_right_trim = shifts_right[trim_first_few:time_window_length].copy()

    theta = np.squeeze(theta)

    # Normalize the data
    Q_trim = (Q_trim - np.min(Q_trim)) / (np.max(Q_trim) - np.min(Q_trim))
    Q_trim = savgol_filter(Q_trim, window_length=100, polyorder=3, axis=0)

    dtheta = theta[1] - theta[0]
    L_theta = [L_thet]
    data_shape = [Ntheta, 1, 1, Nt]
    Q_tmp = np.reshape(Q_trim, data_shape)

    trafo_1 = transforms(data_shape, L_theta, shifts=shifts_left_trim,
                         dx=[dtheta],
                         use_scipy_transform=False,
                         use_cubic_spline=True,
                         interp_order=5)
    trafo_2 = transforms(data_shape, L_theta, shifts=shifts_right_trim,
                         dx=[dtheta],
                         use_scipy_transform=False,
                         use_cubic_spline=True,
                         interp_order=5)

    interp_err = give_interpolation_error(Q_tmp, trafo_2)
    print("Transformation interpolation error =  %4.4e " % interp_err)

    trafos = [trafo_1, trafo_2]
    qmat = np.reshape(Q_trim, [-1, Nt])
    [N, M] = np.shape(qmat)

    # Constant parameters
    alpha0 = N * M / (4 * np.sum(np.abs(qmat))) * alpha  # Parameter for data fitting dual
    beta0 = N * M / (4 * np.sum(np.abs(qmat))) * beta  # Parameter for nonlinearity equality dual
    lamda0 = [lamda[0], lamda[1]]  # Parameter for nuclear norm weighing of the traveling frames
    gamma0 = [gamma[0], gamma[1]]  # TV regularization of traveling wave time amplitudes
    tau0 = tau
    eta0 = 1 / np.sqrt(np.maximum(M, N)) * eta
    omega0 = omega
    dt = t[1] - t[0]

    ret = shifted_POD_nl(Q_trim, trafos, nmodes_max=np.array([nmodes[0], nmodes[1], nmodes[2]]), eps=1e-16,
                         Niter=spod_iter, use_rSVD=True,
                         alpha=alpha0, beta=beta0, lamda=lamda0, gamma=gamma0, tau=tau0, eta=eta0, omega=omega0,
                         dt=dt, dtol=1e-5)

    sPOD_frames, Qtilde, Q_nl, E, ranks = ret.frames, ret.data_approx, ret.nonlinear_matrix, ret.noise_matrix, ret.ranks

    Q1 = sPOD_frames[0].build_field()
    Q2 = sPOD_frames[1].build_field()

    T1Q1 = trafo_1.apply(Q1)
    T2Q2 = trafo_2.apply(Q2)

    return [Qtilde, T1Q1, T2Q2, Q_nl, Q1, Q2, Q_trim]


def plot_sPOD_1D_frames(Q_sPOD, theta, t, trim_first_few, time_window_length):
    cmap = 'hot'

    Qtilde = Q_sPOD[0]
    T1Q1 = Q_sPOD[1]
    T2Q2 = Q_sPOD[2]
    Q_nl = Q_sPOD[3]
    Q1 = Q_sPOD[4]
    Q2 = Q_sPOD[5]
    Q = Q_sPOD[6]

    [theta_grid, t_grid] = np.meshgrid(theta, t[trim_first_few:time_window_length])
    theta_grid = theta_grid.T
    t_grid = t_grid.T

    qmin = np.min(Q)
    qmax = np.max(Q)
    fig, axs = plt.subplots(2, 4, num=3, sharey=True, figsize=(16, 16))
    bottom, top = 0.15, 0.9
    left, right = 0.1, 0.85
    fig.subplots_adjust(top=top, bottom=bottom, left=left, right=right, hspace=0.3, wspace=0.2)

    im = axs[0, 0].pcolormesh(theta_grid, t_grid, Qtilde, cmap=cmap, vmin=qmin, vmax=qmax)
    axs[0, 0].axis('auto')
    axs[0, 0].set_title(r"$\tilde{Q}$")
    axs[0, 0].set_yticks([], [])
    axs[0, 0].set_xticks([], [])

    axs[1, 0].pcolormesh(theta_grid, t_grid, T1Q1, cmap=cmap, vmin=qmin, vmax=qmax)
    axs[1, 0].axis('auto')
    axs[1, 0].set_title(r"$\mathbf{T}_1 \mathbf{Q}_1$")
    axs[1, 0].set_yticks([], [])
    axs[1, 0].set_xticks([], [])


    axs[0, 1].pcolormesh(theta_grid, t_grid, T1Q1, cmap=cmap, vmin=qmin, vmax=qmax)
    axs[0, 1].axis('auto')
    axs[0, 1].set_title(r"$\mathbf{T}_1\mathbf{Q}_1$")
    axs[0, 1].set_yticks([], [])
    axs[0, 1].set_xticks([], [])

    axs[1, 1].pcolormesh(theta_grid, t_grid, Q1, cmap=cmap, vmin=qmin, vmax=qmax)
    axs[1, 1].axis('auto')
    axs[1, 1].set_title(r"$\mathbf{Q}_1$")
    axs[1, 1].set_yticks([], [])
    axs[1, 1].set_xticks([], [])


    axs[0, 2].pcolormesh(theta_grid, t_grid, T2Q2, cmap=cmap, vmin=qmin, vmax=qmax)
    axs[0, 2].axis('auto')
    axs[0, 2].set_title(r"$\mathbf{T}_2\mathbf{Q}_2$")
    axs[0, 2].set_yticks([], [])
    axs[0, 2].set_xticks([], [])

    axs[1, 2].pcolormesh(theta_grid, t_grid, T2Q2, cmap=cmap, vmin=qmin, vmax=qmax)
    axs[1, 2].axis('auto')
    axs[1, 2].set_title(r"$\mathbf{T}_2\mathbf{Q}_2$")
    axs[1, 2].set_yticks([], [])
    axs[1, 2].set_xticks([], [])


    axs[0, 3].pcolormesh(theta_grid, t_grid, Q_nl, cmap=cmap, vmin=qmin, vmax=qmax)
    axs[0, 3].axis('auto')
    axs[0, 3].set_title(r"$\mathbf{Q}_{nl}$")
    axs[0, 3].set_yticks([], [])
    axs[0, 3].set_xticks([], [])

    axs[1, 3].pcolormesh(theta_grid, t_grid, Q2, cmap=cmap, vmin=qmin, vmax=qmax)
    axs[1, 3].axis('auto')
    axs[1, 3].set_title(r"$\mathbf{Q}_2$")
    axs[1, 3].set_yticks([], [])
    axs[1, 3].set_xticks([], [])

    cbar_ax = fig.add_axes([0.90, bottom, 0.01, top - bottom])
    fig.colorbar(im, cax=cbar_ax)

    fig.supylabel(r"$t$")
    fig.supxlabel(r"$\theta$")

    fig.savefig("Figure_1_7" + ".png", dpi=200, transparent=True, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":

    dir = "/Users/shubhadityaburela/MATLAB/data/data_output"
    variable_folder = "00_hsv"
    filename = "BD0041.mat"

    try:
        matlab_files = read_matlab(dir, variable_folder, filename)
    except Exception as e:
        print(f"data is missing (Please contact the developer): {e}")
        sys.exit(1)


    RDC_data = data_luminosity(matlab_files)

    # Plot the luminosity snapshot data
    plot_luminosity_1d(RDC_data.lumCenter.T, time_window_length=250)

    # Perform FFT on the data
    luminosity_fft = fft_luminosity(RDC_data.lumCenter.T, theta=RDC_data.theta, theta_pos=60)

    # Plot the FFT luminosity
    freq = fftfreq(RDC_data.m, RDC_data.dt)[:RDC_data.m // 2] / 1000
    ampl = 2.0 / RDC_data.m * np.abs(luminosity_fft[0:RDC_data.m // 2])
    ampl = ampl / np.max(ampl)

    # Finding the most occurring Frequency
    max_indices = np.argpartition(ampl, -2)[-2:]
    max_idx = np.max(max_indices)
    freq = freq[max_idx]

    t = np.arange(RDC_data.m)
    ang_velocity = 2 * np.pi * freq * 1000  # Multiply 1000 to convert to Hz
    velocity = RDC_data.RA * ang_velocity / 1000  # Divide by 1000 for mm/sec -> m/sec
    shift_1 = (ang_velocity * (RDC_data.dt * t))[::-1]
    shift_2 = (ang_velocity * (RDC_data.dt * t))[::-1]

    # Applying sPOD on the 1D snapshot data
    print("#############################################")
    print("sPOD run started....")
    time_window_length = 250
    trim_first_few = 0

    alpha = 0.0015
    beta = 0.1
    lamda = [1, 1]
    gamma = [1e-7, 1e-7]
    tau = 0.45
    eta = 0.055
    omega = 1e8
    nmodes_max = [10, 2, 2]

    shift_left = shift_1 - shift_1[time_window_length - 1]
    shift_right = shift_2 - shift_2[time_window_length - 1]

    Q_sPOD = sPOD_1D(RDC_data.lumCenter.T, RDC_data.theta, RDC_data.dt * t, 2 * np.pi,
                     len(RDC_data.theta), -shift_left, shift_right,
                     trim_first_few=trim_first_few,
                     time_window_length=time_window_length,
                     alpha=alpha, beta=beta, lamda=lamda, gamma=gamma, tau=tau, eta=eta, omega=omega,
                     nmodes=nmodes_max,
                     spod_iter=130
                     )

    # Plot the sPOD results for the 1D data
    plot_sPOD_1D_frames(Q_sPOD, np.squeeze(RDC_data.theta), t, trim_first_few, time_window_length)

