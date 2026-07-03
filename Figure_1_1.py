import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse


def generate_diffusion_snapshots(l=100.0, T=100.0, Nx=3201, Nt=2800, cfl=0.1):
    """
    Solves 1D diffusion equation using Explicit Euler and 6th-order central FD.
    Returns the snapshot matrix qs_stat.
    """
    # 1. Grid setup
    # endpoint=False ensures the grid is strictly periodic (x=0 and x=l don't overlap)
    x = np.linspace(0, l, Nx, endpoint=False)
    dx = l / Nx
    dt = T / Nt

    # 2. Parameter Handling
    # The parameters T, Nt, and Nx explicitly fix dt and dx.
    # For a purely diffusive system, CFL = epsilon * dt / dx^2.
    # To strictly satisfy your request for cfl=1, epsilon is uniquely determined.
    epsilon = cfl * (dx ** 2) / dt * 3

    # If a purely random epsilon is strictly required regardless of CFL,
    # you can swap to this line instead:
    # epsilon = np.random.uniform(1e-5, 1e-3)

    # 3. Initial condition
    q = np.exp(-((x - l / 20) ** 2) / 0.01)

    # 4. Initialize snapshot matrix
    qs_stat = np.zeros((Nx, Nt))

    # 5. Time Integration
    for n in range(Nt):
        # Store current state as a column snapshot
        qs_stat[:, n] = q

        # 6th-order central finite difference for the 2nd spatial derivative
        # Coefficients: [2, -27, 270, -490, 270, -27, 2] / 180
        d2q_dx2 = (
                          2 * np.roll(q, 3)
                          - 27 * np.roll(q, 2)
                          + 270 * np.roll(q, 1)
                          - 490 * q
                          + 270 * np.roll(q, -1)
                          - 27 * np.roll(q, -2)
                          + 2 * np.roll(q, -3)
                  ) / (180.0 * dx ** 2)

        # Explicit Euler step
        q = q + dt * epsilon * d2q_dx2

    return qs_stat


def RHS_primal(q, A):
    return A @ q


def TI_primal(q, A, Nx, Nt, dt):
    # Time loop
    qs = np.zeros((Nx, Nt))
    qs[:, 0] = q
    for n in range(1, Nt):
        qs[:, n] = explicit_euler_FOM(RHS_primal, qs[:, n - 1], dt, A)
    return qs


def explicit_euler_FOM(RHS: callable,
                       q0: np.ndarray,
                       dt: float,
                       A: np.ndarray) -> np.ndarray:
    """
    Explicit (forward) Euler one-step integrator.

    By convention this implementation uses the control sampled at the left endpoint (u1).
    Signature mirrors rk4_FOM so it can be swapped into existing time loops.
    """
    k1 = RHS(q0, A)
    q1 = q0 + dt * k1
    return q1

class CoefficientMatrix:
    def __init__(self, orderDerivative: str, Nxi: int, Neta: int, periodicity: str, dx, dy) -> None:

        # Private variables
        self.__Nxi = Nxi
        self.__Neta = Neta
        self.__GradCoef = None  # Coefficient array for the matrix creation. More details in self.stencil_selection
        self.__DivCoef = None
        self.__GradCoefUL = None
        self.__GradCoefBR = None
        self.__DivCoefUL = None
        self.__DivCoefBR = None
        self.__LaplaceCoeff = None

        # Coefficient Matrices to be used in Solver
        self.Grad_Xi = None
        self.Div_Xi = None
        self.Grad_Eta = None
        self.Div_Eta = None
        self.Grad_Xi_kron = None  # Coefficient Matrices in the Kronecker form
        self.Div_Xi_kron = None
        self.Grad_Eta_kron = None
        self.Div_Eta_kron = None
        self.Laplace = None

        ########################################################
        # Matrix generation steps
        # 1. Stencil selection
        self.__StencilSelection(orderDerivative)

        # 2. Matrix assembly
        if periodicity == "Periodic":
            self.Grad_Xi = self.D1_periodic(self.__GradCoef, self.__Nxi, dx)
            self.Div_Xi = self.D1_periodic(self.__DivCoef, self.__Nxi, dx)
            self.Laplace = self.D1_periodic(self.__LaplaceCoeff, self.__Nxi, dx ** 2)
            if self.__Neta == 1:
                self.Grad_Eta = 0
                self.Div_Eta = 0
            else:
                self.Grad_Eta = self.D1_periodic(self.__GradCoef, self.__Neta, dy)
                self.Div_Eta = self.D1_periodic(self.__DivCoef, self.__Neta, dy)
        elif periodicity == "NonPeriodic":
            self.Grad_Xi = self.D1_nonperiodic(self.__GradCoef, self.__Nxi, dx, self.__GradCoefUL, self.__GradCoefBR)
            self.Div_Xi = self.D1_nonperiodic(self.__DivCoef, self.__Nxi, dx, self.__DivCoefUL, self.__DivCoefBR)
            if self.__Neta == 1:
                self.Grad_Eta = 0
                self.Div_Eta = 0
            else:
                self.Grad_Eta = self.D1_nonperiodic(self.__GradCoef, self.__Neta, dy, self.__GradCoefUL, self.__GradCoefBR)
                self.Div_Eta = self.D1_nonperiodic(self.__DivCoef, self.__Neta, dy, self.__DivCoefUL, self.__DivCoefBR)
        else:
            print('Please select either Periodic or NonPeriodic accordingly')

        # Create the matrices in Kronecker form
        self.Grad_Xi_kron = sparse.kron(sparse.eye(self.__Neta, format="csc"), self.Grad_Xi, format="csc")
        self.Div_Xi_kron = sparse.kron(sparse.eye(self.__Neta, format="csc"), self.Div_Xi, format="csc")
        self.Grad_Eta_kron = sparse.kron(self.Grad_Eta, sparse.eye(self.__Nxi, format="csc"), format="csc")
        self.Div_Eta_kron = sparse.kron(self.Div_Eta, sparse.eye(self.__Nxi, format="csc"), format="csc")

        # Laplace matrices
        if periodicity == "Periodic":
            P_Xi = 1
            P_Eta = 1
        else:
            p_Xi = sparse.eye(self.__Nxi, format="csc")
            p_Xi[0, 0] = 0
            p_Xi[-1, -1] = 0
            P_Xi = sparse.kron(sparse.eye(self.__Neta, format="csc"), p_Xi, format="csc")

            p_Eta = sparse.eye(self.__Neta, format="csc")
            p_Eta[0, 0] = 0
            p_Eta[-1, -1] = 0
            P_Eta = sparse.kron(p_Eta, sparse.eye(self.__Nxi, format="csc"), format="csc")

        P = P_Xi * P_Eta

        self.Laplace_kron = sparse.kron(sparse.eye(self.__Neta, format="csc"), self.Laplace, format="csc")
        ########################################################

    def __StencilSelection(self, orderDerivative):
        # First derivative accuracy order stencil
        if orderDerivative == '1stOrder':
            self.__GradCoef = np.array([0, -1, 1, 0, 0])
            self.__DivCoef = np.array([0, 0, -1, 1, 0])
            self.__LaplaceCoeff = np.array([0, 0, 0, 0, 0])
        elif orderDerivative == '2ndOrder':  # Central finite difference
            self.__GradCoef = np.array([0, -1 / 2, 0, 1 / 2, 0])
            self.__DivCoef = np.array([0, 0, -3 / 2, 2, -1 / 2])
            self.__LaplaceCoeff = np.array([0, 0, 0, 0, 0])
        elif orderDerivative == '3rdOrder':
            self.__GradCoefUL = np.array([[-11 / 6, 3, -3 / 2, 1 / 3],
                                          [-1 / 3, -1 / 2, 1, -1 / 6]])  # Non periodic (left)
            self.__GradCoef = np.array([1 / 6, -1, 1 / 2, 1 / 3, 0])  # inner
            self.__GradCoefBR = np.array([-1 / 3, 3 / 2, -3, 11 / 6])

            self.__DivCoefUL = np.array([-11 / 6, 3, -3 / 2, 1 / 3])  # Non periodic (left)
            self.__DivCoef = np.array([0, -1 / 3, -1 / 2, 1, -1 / 6])  # inner
            self.__DivCoefBR = np.array([[1 / 6, -1, 1 / 2, 1 / 3],
                                         [-1 / 3, 3 / 2, -3, 11 / 6]])  # right
        elif orderDerivative == '5thOrder':
            self.__GradCoefUL = np.array([[-137 / 60, 5, -5, 10 / 3, -5 / 4, 1 / 5],
                                          [-1 / 5, -13 / 12, 2, -1, 1 / 3, -1 / 20],
                                          [1 / 20, -1 / 2, -1 / 3, 1, -1 / 4, 1 / 30]])
            self.__GradCoef = np.array([-2, 15, -60, 20, 30, -3, 0]) / 60
            self.__GradCoefBR = np.array([[1 / 20, -1 / 3, 1, -2, 13 / 12, 1 / 5],
                                          [-1 / 5, 5 / 4, -10 / 3, 5, -5, 137 / 60]])

            self.__DivCoefUL = np.array([[-137 / 60, 5, -5, 10 / 3, -5 / 4, 1 / 5],
                                         [-1 / 5, -13 / 12, 2, -1, 1 / 3, -1 / 20]])
            self.__DivCoef = np.array([0, 3, -30, -20, 60, -15, 2]) / 60
            self.__DivCoefBR = np.array([[-1 / 30, 1 / 4, -1, 1 / 3, 1 / 2, -1 / 20],
                                         [1 / 20, -1 / 3, 1, -2, 13 / 12, 1 / 5],
                                         [-1 / 5, 5 / 4, -10 / 3, 5, -5, 137 / 60]])
        elif orderDerivative == '6thOrder':  # This is a central finite difference stencil
            self.__GradCoef = np.array([-1, 9, -45, 0, 45, -9, 1]) / 60
            self.__DivCoef = np.array([0, 0, 0, 0, 0, 0, 0]) / 60
            self.__LaplaceCoeff = np.array([2, -27, 270, -490, 270, -27, 2]) / 180
        elif orderDerivative == '7thOrder':
            self.__GradCoef = np.array([3, -28, 126, -420, 105, 252, -42, 4, 0]) / (140 * 3)
            self.__DivCoef = np.array([0, -4, 42, -252, -105, 420, -126, 28, -3]) / (140 * 3)
        elif orderDerivative == '8thOrder':  # This is a central finite difference stencil
            self.__GradCoef = np.array([3, -32, 168, -672, 0, 672, -168, 32, -3]) / 840
            self.__DivCoef = np.array([0, 0, 0, 0, 0, 0, 0]) / 60
            self.__LaplaceCoeff = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0]) / 180
        elif orderDerivative == 'Upwind':
            self.__GradCoef = np.array([0, -1, 1, 0, 0])
            self.__DivCoef = np.array([0, 0, 0, 0, 0])
            self.__LaplaceCoeff = np.array([0, 0, 0, 0, 0])
        else:
            raise NotImplemented("Please select the derivative order from the list already implemented")

        pass

    @staticmethod
    def D1_periodic(Coeffs, N, h):
        diagonalLow = int(-(len(Coeffs) - 1) / 2)
        diagonalUp = int(-diagonalLow)

        D_1 = sparse.csc_matrix(np.zeros((N, N)))

        for k in range(diagonalLow, diagonalUp + 1):
            D_1 = D_1 + Coeffs[k - diagonalLow] * sparse.csc_matrix(np.diag(np.ones(N - abs(k)), k))
            if k < 0:
                D_1 = D_1 + Coeffs[k - diagonalLow] * sparse.csc_matrix(
                    np.diag(np.ones(abs(k)), N + k))
            if k > 0:
                D_1 = D_1 + Coeffs[k - diagonalLow] * sparse.csc_matrix(
                    np.diag(np.ones(abs(k)), -N + k))

        return D_1 / h

    # In non-periodic cases we need to adjust for the boundary nodes. Therefore, we apply BlockUL and BlockBR matrices
    # for that purpose
    @staticmethod
    def D1_nonperiodic(Coeffs, N, h, BlockUL, BlockBR):
        diagonalLow = int(-(len(Coeffs) - 1) / 2)
        diagonalUp = int(-diagonalLow)

        D_1 = sparse.csr_matrix(np.zeros((N, N)))

        for k in range(diagonalLow, diagonalUp + 1):
            D_1 = D_1 + Coeffs[k - diagonalLow] * sparse.csr_matrix(np.diag(np.ones(N - abs(k)), k))

        a = BlockUL.shape[0]
        b = BlockUL.shape[1]
        D_1[0:a, 0:b] = BlockUL

        a = BlockBR.shape[0]
        b = BlockBR.shape[1]
        D_1[D_1.shape[0] - a:D_1.shape[0], D_1.shape[1] - b:D_1.shape[1]] = BlockBR

        return D_1 / h

class advection:
    def __init__(self, Lx: float, Nx: int, timesteps: int, cfl: float, tilt_from: int, v_x: float, v_x_t: float,
                 variance: float, offset: float) -> None:
        # Assertion statements for checking the sanctity of the input variables
        assert Nx > 0, f"Please input sensible values for the X grid points"
        assert timesteps >= 0, f"Please input sensible values for time steps"

        # First we define the public variables of the class. All the variables with "__" in front are private variables
        self.X = None
        self.dx = None
        self.t = None
        self.dt = None

        # Private variables
        self.Lx = Lx
        self.Nx = Nx
        self.Nt = timesteps
        self.cfl = cfl

        # Order of accuracy for the derivative matrices of the first and second order
        self.firstderivativeOrder = "Upwind"

        self.v_x = v_x * np.ones(self.Nt)
        self.C = 1.0

        self.v_x_target = self.v_x.copy()
        self.v_x_target[tilt_from:] = v_x_t
        self.tilt_from = tilt_from
        self.CTC_end_index = None

        self.variance = variance  # Variance of the gaussian for the initial condition
        self.offset = offset  # Offset from where the wave starts

    def Grid(self):
        self.X = np.arange(1, self.Nx + 1) * self.Lx / self.Nx
        self.dx = self.X[1] - self.X[0]

        self.dt = self.dx / self.v_x[0]
        self.t = self.dt * np.arange(self.Nt)

        self.CTC_end_index = np.abs(self.X - self.v_x[0] * self.t[self.tilt_from]).argmin()

        print('dt = ', self.dt)
        print('Final time : ', self.t[-1])


# Grid parameters
Nx, Nt, cfl_fac = 3201, 2800, 1
wf = advection(Lx=100, Nx=Nx, timesteps=Nt,
               cfl=(8 / 6) / cfl_fac, tilt_from=3 * Nt // 4,
               v_x=0.55, v_x_t=0.9,
               variance=1, offset=20)
wf.Grid()


# Build coefficient matrices
Mat = CoefficientMatrix(orderDerivative=wf.firstderivativeOrder,
                        Nxi=wf.Nx, Neta=1,
                        periodicity='Periodic',
                        dx=wf.dx, dy=0)
A_p = - wf.v_x[0] * Mat.Grad_Xi_kron
A_a = A_p.transpose()


# Solve uncontrolled FOM once
qs0 = np.exp(-((wf.X - wf.Lx / wf.offset) ** 2) / wf.variance)
qs_org = TI_primal(qs0, A_p, wf.Nx, wf.Nt, wf.dt)
qs_stat = generate_diffusion_snapshots()


# 1. Compute full singular values (no need for U and V if using the Frobenius norm trick)
s_org_full = np.linalg.svd(qs_org, compute_uv=False)
s_stat_full = np.linalg.svd(qs_stat, compute_uv=False)

# 2. Truncate and normalize the first 100 values for the decay plots
s_org = s_org_full[:100]
s_stat = s_stat_full[:100]

s_norm_org = s_org / s_org[0]
s_norm_stat = s_stat / s_stat[0]
idx = np.arange(1, len(s_norm_org) + 1)

# 3. Calculate Relative Reconstruction Error efficiently using singular values
norm_org_frob = np.sqrt(np.sum(s_org_full ** 2))
norm_stat_frob = np.sqrt(np.sum(s_stat_full ** 2))

# err[k] = sqrt(sum of remaining singular values squared) / total_norm
err_org = np.array([np.sqrt(np.sum(s_org_full[k:] ** 2)) / norm_org_frob for k in idx])
err_stat = np.array([np.sqrt(np.sum(s_stat_full[k:] ** 2)) / norm_stat_frob for k in idx])


# Increased width from 12 to 17 to comfortably fit the 3rd column
fig = plt.figure(figsize=(17, 10))
gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.30)

# ----- Left column: Matrices -----
ax_l_top = fig.add_subplot(gs[0, 0])
pcm1 = ax_l_top.pcolormesh(qs_org.T, shading="auto")
ax_l_top.set_title("1D advection")
ax_l_top.axis("off")

ax_l_bot = fig.add_subplot(gs[1, 0])
pcm2 = ax_l_bot.pcolormesh(qs_stat.T, shading="auto")
ax_l_bot.set_title("1D diffusion")
ax_l_bot.axis("off")

# ----- Middle column: Singular Value Decay -----
ax_m_top = fig.add_subplot(gs[0, 1])
ax_m_top.semilogy(
    idx, s_norm_org,
    label=r"$\mathbf{Q}$",
    color="brown",
    marker="o",
    linestyle="None",
    markersize=2
)
ax_m_top.set_title("Singular value decay")
ax_m_top.set_xlabel(r"Num. of singular vals.")
ax_m_top.set_ylabel(r"$\sigma_k / \sigma_0$")
ax_m_top.set_ylim(1e-20, 10)
ax_m_top.grid(True, linestyle="--", alpha=0.75)

ax_m_bot = fig.add_subplot(gs[1, 1])
ax_m_bot.semilogy(
    idx, s_norm_stat,
    label=r"$\mathbf{T}^{-1}\mathbf{Q}$",
    color="green",
    marker="+",
    linestyle="None",
    markersize=2
)
ax_m_bot.set_title("Singular value decay")
ax_m_bot.set_xlabel(r"Num. of singular vals.")
ax_m_bot.set_ylabel(r"$\sigma_k / \sigma_0$")
ax_m_bot.set_ylim(1e-20, 10)
ax_m_bot.grid(True, linestyle="--", alpha=0.75)

# ----- Right column: Reconstruction Error -----
ax_r_top = fig.add_subplot(gs[0, 2])
ax_r_top.semilogy(
    idx, err_org,
    label=r"Error $\mathbf{Q}$",
    color="brown",
    marker="o",
    linestyle="-",
    linewidth=1,
    markersize=2
)
ax_r_top.set_title("Error decay")
ax_r_top.set_xlabel(r"Num. of modes ($k$)")
ax_r_top.set_ylabel(r"$||\mathbf{Q} - \tilde{\mathbf{Q}}||_F / ||\mathbf{Q}||_F$")
ax_r_top.set_ylim(1e-20, 10)
ax_r_top.grid(True, linestyle="--", alpha=0.75)

ax_r_bot = fig.add_subplot(gs[1, 2])
ax_r_bot.semilogy(
    idx, err_stat,
    label=r"Error $\mathbf{T}^{-1}\mathbf{Q}$",
    color="green",
    marker="+",
    linestyle="-",
    linewidth=1,
    markersize=2
)
ax_r_bot.set_title("Error decay")
ax_r_bot.set_xlabel(r"Num. of modes ($k$)")
ax_r_bot.set_ylabel(r"$||\mathbf{Q} - \tilde{\mathbf{Q}}||_F / ||\mathbf{Q}||_F$")
ax_r_bot.set_ylim(1e-20, 10)
ax_r_bot.grid(True, linestyle="--", alpha=0.75)

fig.savefig("Figure_1_1" + ".png", dpi=200, transparent=True, bbox_inches="tight")
plt.close(fig)

