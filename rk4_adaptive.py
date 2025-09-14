import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import InterpolatedUnivariateSpline

# --- Equation of State (BSk24) ---
BSK24_EOS_COEFFS = np.loadtxt('./M-r-test_problem/bsk24.txt')

def bsk24_log_pressure(log_rho, coeffs=BSK24_EOS_COEFFS):
    """Calculates log10(Pressure) from log10(Density) using BSk24 EOS."""
    p = coeffs
    xi = log_rho

    linear_term = lambda p1, p2, x: (p1 + p2 * x)
    exp_term = lambda p1, p2, x: 1 / (np.exp(p1 * (p2 - x)) + 1)
    lorentz_term = lambda p1, p2, p3, x: p1 / (1 + (p2 * (x - p3))**2)

    term1_num = p[0] + p[1] * xi + p[2] * xi**3
    term1_den = 1 + p[3] * xi
    term1 = (term1_num / term1_den) * exp_term(p[4], p[5], xi)
    
    term2 = linear_term(p[6], p[7], xi) * exp_term(p[8], p[5], xi)
    term3 = linear_term(p[9], p[10], xi) * exp_term(p[11], p[12], xi)
    term4 = linear_term(p[13], p[14], xi) * exp_term(p[15], p[16], xi)
    term5 = lorentz_term(p[17], p[19], p[18], xi)
    term6 = lorentz_term(p[20], p[22], p[21], xi)
    
    return term1 + term2 + term3 + term4 + term5 + term6

# --- EOS Interpolation and Derivatives ---
log_rho_grid = np.linspace(6, 16, 3000)
log_pressure_spline = InterpolatedUnivariateSpline(log_rho_grid, bsk24_log_pressure(log_rho_grid), k=5)
dlogP_dlogRho_spline = log_pressure_spline.derivative()

def get_pressure_from_density(rho):
    log_rho = np.log10(rho)
    log_p = bsk24_log_pressure(log_rho)
    return 10**log_p

# --- Physical Constants (CGS) ---
PI = np.pi
C_LIGHT = 2.99792458e10
G_CONST = 6.67259e-8
M_SUN_G = 1.988416e33

# --- TOV Equations ---
def tov_equations(r, state_vector):
    """Defines the system of differential equations for TOV."""
    rho, m = state_vector
    
    if rho <= 0: return [0, 0]
    
    p = get_pressure_from_density(rho)
    log_rho = np.log10(rho)
    dlogP_dlogRho = dlogP_dlogRho_spline(log_rho)
    
    dp_drho = dlogP_dlogRho * p / rho
    
    # Relativistic corrections
    term_p_rho = 1 + p / (rho * C_LIGHT**2)
    term_m_r = 1 + (4 * PI * p * r**3) / (m * C_LIGHT**2)
    term_schw = 1 / (1 - (2 * G_CONST * m) / (C_LIGHT**2 * r))
    
    drho_dr = (-G_CONST * rho * m / r**2) * (1 / dp_drho) * term_p_rho * term_m_r * term_schw
    dm_dr = 4 * PI * r**2 * rho
    
    return [drho_dr, dm_dr]

# --- Solvers ---
def rk4_step(x, y, dx, f):
    """Performs a single RK4 step."""
    y = np.array(y, dtype=float)
    k1 = dx * np.array(f(x, y))
    k2 = dx * np.array(f(x + 0.5 * dx, y + 0.5 * k1))
    k3 = dx * np.array(f(x + 0.5 * dx, y + 0.5 * k2))
    k4 = dx * np.array(f(x + dx, y + k3))
    
    x_new = x + dx
    y_new = y + (k1 + 2*k2 + 2*k3 + k4) / 6.0
    return x_new, y_new

def adaptive_rk4_solver(x, y, dx, f, atol, rtol, max_factor, min_factor):
    """Performs an adaptive RK4 step."""
    # Full step
    _, y1 = rk4_step(x, y, dx, f)
    
    # Two half steps
    dx_half = dx / 2.0
    x_mid, y_mid = rk4_step(x, y, dx_half, f)
    x_new, y2 = rk4_step(x_mid, y_mid, dx_half, f)
    
    error = np.abs(y2 - y1)
    tolerance = atol + rtol * np.abs(y2)
    
    ratio = error / tolerance
    max_ratio = np.max(ratio)
    
    if max_ratio <= 1: # Step accepted
        x_next, y_next = x_new, y2
        factor = min(max_factor, max(0.1, 0.9 * max_ratio**(-0.2)))
    else: # Step rejected
        x_next, y_next = x, y
        factor = max(min_factor, min(max_factor, 0.9 * max_ratio**(-0.2)))
        
    dx_new = dx * factor
    return x_next, y_next, dx_new

# --- Integration Parameters ---
RHO_SURFACE_THRESHOLD = 10**6
R_MAX_CM = 20 * 1e5
R_MIN_CM = 100.0

CENTRAL_DENSITY = 7.31e14
INITIAL_MASS = 4 * PI / 3 * R_MIN_CM**3 * CENTRAL_DENSITY

# --- SciPy `solve_ivp` Integration ---
def surface_event(r, y): return y[0] - RHO_SURFACE_THRESHOLD
surface_event.terminal = True
surface_event.direction = -1

scipy_sol = solve_ivp(
    tov_equations, [R_MIN_CM, R_MAX_CM], [CENTRAL_DENSITY, INITIAL_MASS],
    method='RK45', max_step=1e2, events=surface_event
)

# --- Custom Adaptive RK4 Integration ---
r_vals, rho_vals, m_vals = [], [], []
state_vector = np.array([CENTRAL_DENSITY, INITIAL_MASS])
radius = R_MIN_CM
dr = 1e3

while radius <= R_MAX_CM and state_vector[0] > RHO_SURFACE_THRESHOLD:
    radius, state_vector, dr = adaptive_rk4_solver(
        radius, state_vector, dr, tov_equations, 
        atol=1e-5, rtol=1e-8, max_factor=2, min_factor=0.5
    )
    r_vals.append(radius)
    rho_vals.append(state_vector[0])
    m_vals.append(state_vector[1])

# --- Final Results ---
final_radius_km = np.array(r_vals) / 1e5
final_mass_solar = np.array(m_vals) / M_SUN_G

print("Custom Adaptive RK4 Results:")
print(f"  Star Radius: {final_radius_km[-1]:.4f} km")
print(f"  Star Mass: {final_mass_solar[-1]:.4f} M_sun")

print("\nSciPy RK45 Results:")
print(f"  Star Radius: {scipy_sol.t[-1] / 1e5:.4f} km")
print(f"  Star Mass: {scipy_sol.y[1, -1] / M_SUN_G:.4f} M_sun")
