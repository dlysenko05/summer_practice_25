import numpy as np
import dedalus.public as d3
from scipy.interpolate import interp1d
import logging

# --- Setup ---
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

# --- Equation of State (BSk24) ---
BSK24_EOS_COEFFS = [
    6.795, 5.552, 0.00435, 0.13963, 3.636, 11.943, 13.848, 1.3031,
    3.644, -30.840, 2.2322, 4.65, 14.290, 30.08, -2.080, 1.10,
    14.71, 0.099, 11.66, 5.00, -0.095, 14.15, 9.1
]

def equation_of_state(rho, coeffs=BSK24_EOS_COEFFS):
    """Calculates pressure from density using the BSk24 EOS."""
    p = coeffs
    xi = np.log10(rho + 1e-20)
    
    term1_num = p[0] + p[1] * xi + p[2] * xi**3
    term1_den = 1 + p[3] * xi
    term1_exp = 1 / (np.exp(p[4] * (xi - p[5])) + 1)
    term1 = (term1_num / term1_den) * term1_exp
    
    term2 = (p[6] + p[7] * xi) / (np.exp(p[8] * (p[5] - xi)) + 1)
    term3 = (p[9] + p[10] * xi) / (np.exp(p[11] * (p[12] - xi)) + 1)
    term4 = (p[13] + p[14] * xi) / (np.exp(p[15] * (p[16] - xi)) + 1)
    term5 = p[17] / (1 + (p[19] * (xi - p[18]))**2)
    term6 = p[20] / (1 + (p[22] * (xi - p[21]))**2)
    
    log10_P = term1 + term2 + term3 + term4 + term5 + term6
    return 10**log10_P

# --- Physical and Numerical Parameters ---
GRID_POINTS = 32
R_INNER_BOUND_CM = 1e2
R_OUTER_GUESS_CM = 12.59e5

# Constants in CGS units
G_CONST = 6.7e-8
C_LIGHT = 3e10
CENTRAL_DENSITY = 7.31e14
TOTAL_MASS_GUESS = 2e33

CENTRAL_PRESSURE = equation_of_state(CENTRAL_DENSITY)

# Dimensionless scaling factors
R0_SCALE = (TOTAL_MASS_GUESS / (4 * np.pi * CENTRAL_DENSITY))**(1/3)
PRESSURE_SCALE_FACTOR = CENTRAL_PRESSURE * R0_SCALE / (G_CONST * TOTAL_MASS_GUESS * CENTRAL_DENSITY)
W_OUTER_INITIAL = R_OUTER_GUESS_CM / R0_SCALE

# --- Dedalus Setup ---
coord = d3.Coordinate('xi')
dist = d3.Distributor(coord, dtype=np.float64)
basis = d3.Chebyshev(coord, size=GRID_POINTS, bounds=(0, 1), dealias=3/2)

xi_field = dist.Field(bases=basis, name='xi_field')
xi = dist.local_grid(basis, scale=1)
xi_field['g'] = xi

# Free parameter for the star's surface radius
surface_radius_param = dist.ScalarField(name='w_surf', dtype=np.float64)
surface_radius_param['g'] = W_OUTER_INITIAL

# Fields
p_profile = dist.Field(bases=basis, name='p_profile')
m_profile = dist.Field(bases=basis, name='m_profile')
tau_p = dist.Field(name='tau_p')
tau_m = dist.Field(name='tau_m')

# --- EOS Interpolation ---
y_min, y_max = 1e-12, 1.0
y_coord = d3.Coordinate('y')
y_dist = d3.Distributor(y_coord, dtype=np.float64)
y_basis = d3.Chebyshev(y_coord, size=GRID_POINTS * 10, bounds=(y_min, y_max))
y_grid = y_dist.local_grid(y_basis)

p_eos_values = np.array([equation_of_state(CENTRAL_DENSITY * y) / CENTRAL_PRESSURE for y in y_grid])
sort_indices = np.argsort(p_eos_values)
p_eos_sorted = p_eos_values[sort_indices]
y_grid_sorted = y_grid[sort_indices]

density_interpolator = interp1d(
    p_eos_sorted, y_grid_sorted, kind='linear', bounds_error=False,
    fill_value=(y_min, y_max), assume_sorted=True
)
p_min_eos, p_max_eos = p_eos_sorted[0], p_eos_sorted[-1]
rho_profile = dist.Field(bases=basis, name='rho_profile')

# --- Helper Functions and Substitutions ---
def update_density_from_pressure(relax_factor=0.4):
    p_profile.change_scales(3/2)
    p_grid_clipped = np.clip(p_profile['g'], p_min_eos, p_max_eos)
    new_density = density_interpolator(p_grid_clipped)
    rho_profile.change_scales(3/2)
    rho_profile['g'] = relax_factor * new_density + (1.0 - relax_factor) * rho_profile['g']

# --- Initial Guess ---
try:
    rk45_data = np.loadtxt('rk45_data.txt')
    rk45_r_km, rk45_P, rk45_m_solar = rk45_data[:, 0], rk45_data[:, 1], rk45_data[:, 2]
    
    r_native_km = xi * surface_radius_param['g'] * R0_SCALE / 1e5
    p_profile['g'] = np.interp(r_native_km, rk45_r_km, rk45_P / CENTRAL_PRESSURE)
    m_profile['g'] = np.interp(r_native_km, rk45_r_km, rk45_m_solar)
    logger.info("Successfully loaded initial guess from rk45_data.txt.")
except FileNotFoundError:
    logger.warning("rk45_data.txt not found. Using default simple initial guess.")
    p_profile['g'] = np.exp(-xi * 2)
    m_profile['g'] = (4 * np.pi / 3 * R_INNER_BOUND_CM**3 * CENTRAL_DENSITY) / TOTAL_MASS_GUESS * (xi**3)

update_density_from_pressure(relax_factor=1.0)

# --- Problem and Equation Definition ---
problem = d3.NLBVP(
    [p_profile, m_profile, tau_p, tau_m, surface_radius_param], 
    namespace=locals()
)
r = xi_field * surface_radius_param
dr_dxi = surface_radius_param
dp_dr = d3.Differentiate(p_profile, coord) / dr_dxi
dm_dr = d3.Differentiate(m_profile, coord) / dr_dxi

# Relativistic corrections
term_p_rho = (1 + p_profile * CENTRAL_PRESSURE / (CENTRAL_DENSITY * C_LIGHT**2))
term_m_r = (1 + 4 * np.pi * r**3 * p_profile * CENTRAL_PRESSURE / (m_profile * TOTAL_MASS_GUESS * C_LIGHT**2))
term_schw = (1 - 2 * G_CONST * m_profile * TOTAL_MASS_GUESS / (r * R0_SCALE * C_LIGHT**2))**(-1)

problem.add_equation(
    "PRESSURE_SCALE_FACTOR * r**2 * dp_dr + m_profile * rho_profile * term_p_rho * term_m_r * term_schw + Lift(tau_p, basis.derivative_basis(1), -1) = 0"
)
problem.add_equation(
    "dm_dr - r**2 * rho_profile + Lift(tau_m, basis.derivative_basis(1), -1) = 0"
)
problem.add_equation("p_profile(xi=0) - 1.0 = 0")
problem.add_equation(
    "m_profile(xi=0) - (4*np.pi/3 * R_INNER_BOUND_CM**3 * CENTRAL_DENSITY) / TOTAL_MASS_GUESS = 0"
)
problem.add_equation("p_profile(xi=1) = 0")

# --- Solver Execution ---
solver = problem.build_solver(ncc_cutoff=1e-6)
pert_norm = np.inf
prev_norm = np.inf
outer_iteration = 0
max_outer_iterations = 100
convergence_tolerance = 1e-8
relax_factor = 0.1

while pert_norm > convergence_tolerance and outer_iteration < max_outer_iterations:
    for _ in range(10):
        solver.newton_iteration()
    
    pert_norm = sum(pert.allreduce_data_norm('c', 2) for pert in solver.perturbations)
    if np.isnan(pert_norm):
        logger.error('NaN detected in perturbation norm. Stopping solver.')
        break
    
    if pert_norm > prev_norm:
        relax_factor = max(relax_factor * 0.8, 0.005)
        logger.info(f'Perturbation norm increased. Reducing relax_factor to {relax_factor:.3f}')
    prev_norm = pert_norm
    
    logger.info(f'Outer Iteration {outer_iteration}: Perturbation norm = {pert_norm:.3e}')
    update_density_from_pressure(relax_factor=relax_factor)
    outer_iteration += 1

status = "Converged" if pert_norm <= convergence_tolerance else "Max iterations reached"
logger.info(f'Solver stopped. Reason: {status}. Final norm: {pert_norm:.3e}')

# --- Post-processing ---
p_profile.change_scales(1)
m_profile.change_scales(1)

radius_km = xi * surface_radius_param['g'] * R0_SCALE / 1e5
pressure_cgs = p_profile['g'] * CENTRAL_PRESSURE
mass_solar = m_profile['g'] * TOTAL_MASS_GUESS / 1.988416e33

logger.info(f"Final Star Radius: {radius_km[-1]:.4f} km, Mass: {mass_solar[-1]:.4f} M_sun")
