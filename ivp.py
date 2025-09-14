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
GRID_POINTS = 128
R_INNER_BOUND_CM = 1e2
R_OUTER_GUESS_CM = 12.59e5
RHO_SURFACE_THRESHOLD = 1e6  # g/cm^3

# Constants in CGS units
G_CONST = 6.7e-8
C_LIGHT = 3e10
CENTRAL_DENSITY = 7.31e14  # rhoc
TOTAL_MASS_GUESS = 2e33     # M

CENTRAL_PRESSURE = equation_of_state(CENTRAL_DENSITY) # Pc

# Dimensionless scaling factors
R0_SCALE = (TOTAL_MASS_GUESS / (4 * np.pi * CENTRAL_DENSITY))**(1/3)
PRESSURE_SCALE_FACTOR = CENTRAL_PRESSURE * R0_SCALE / (G_CONST * TOTAL_MASS_GUESS * CENTRAL_DENSITY)
W_INNER = R_INNER_BOUND_CM / R0_SCALE
W_OUTER_INITIAL = R_OUTER_GUESS_CM / R0_SCALE

# --- Dedalus Setup ---
coord = d3.Coordinate('xi')
dist = d3.Distributor(coord, dtype=np.float64)
basis = d3.Chebyshev(coord, size=GRID_POINTS, bounds=(0, W_OUTER_INITIAL), dealias=3/2)

xi_field = dist.Field(bases=basis, name='xi_field')
xi = dist.local_grid(basis, scale=1)
xi_field['g'] = xi

# Dimensionless fields
p_profile = dist.Field(bases=basis, name='p_profile')  # P/Pc
m_profile = dist.Field(bases=basis, name='m_profile')  # m/M
rho_profile = dist.Field(bases=basis, name='rho_profile')  # rho/rhoc

# --- EOS Interpolation for Solver ---
y_min, y_max = 1e-15, 1.0
y_coord = d3.Coordinate('y')
y_dist = d3.Distributor(y_coord, dtype=np.float64)
y_basis = d3.Chebyshev(y_coord, size=GRID_POINTS * 10, bounds=(y_min, y_max))
y_grid = y_dist.local_grid(y_basis)

p_eos_values = np.array([equation_of_state(CENTRAL_DENSITY * y) / CENTRAL_PRESSURE for y in y_grid])
sort_indices = np.argsort(p_eos_values)
p_eos_sorted = p_eos_values[sort_indices]
y_grid_sorted = y_grid[sort_indices]

density_interpolator = interp1d(
    p_eos_sorted, y_grid_sorted, kind='cubic', bounds_error=False,
    fill_value=(y_min, y_max), assume_sorted=True
)

# --- Initial Conditions ---
p_profile['g'] = 1.0
m_profile['g'] = 0.0

try:
    rk45_data = np.loadtxt('rk45_data.txt')
    rk45_r_cm = rk45_data[:, 0] * 1e5
    rk45_P = rk45_data[:, 1]
    rk45_m_g = rk45_data[:, 2] * 1.988416e33
    
    r_interp_cm = xi * R0_SCALE
    p_profile['g'] = np.interp(r_interp_cm, rk45_r_cm, rk45_P / CENTRAL_PRESSURE)
    m_profile['g'] = np.interp(r_interp_cm, rk45_r_cm, rk45_m_g / TOTAL_MASS_GUESS)
    logger.info("Successfully loaded initial guess from rk45_data.txt.")
except FileNotFoundError:
    logger.warning("rk45_data.txt not found. Using default simple initial guess.")

p_grid = np.clip(p_profile['g'], 0.0, 1.0)
rho_profile['g'] = density_interpolator(p_grid)

# --- Problem Definition ---
problem = d3.IVP([p_profile, m_profile], namespace=locals())
problem.add_equation(
    (d3.dt(p_profile),
     - PRESSURE_SCALE_FACTOR * xi_field**2 * d3.Differentiate(p_profile, coord) / W_OUTER_INITIAL
     - m_profile * rho_profile * (1 + p_profile * CENTRAL_PRESSURE / (CENTRAL_DENSITY * C_LIGHT**2))
     * (1 + 4 * np.pi * xi_field**3 * p_profile * CENTRAL_PRESSURE / (m_profile * TOTAL_MASS_GUESS * C_LIGHT**2))
     * (1 - 2 * G_CONST * m_profile * TOTAL_MASS_GUESS / (xi_field * R0_SCALE * C_LIGHT**2))**(-1))
)
problem.add_equation((d3.dt(m_profile), -xi_field**2 * rho_profile))

# --- Solver Execution ---
solver = problem.build_solver(d3.RK443)
solver.stop_sim_time = 20.0
dt = 1e-4
time = R_INNER_BOUND_CM

rho_surface = rho_profile(xi=1).evaluate()['g'][0] * CENTRAL_DENSITY
iteration = 0

while solver.proceed and rho_surface > RHO_SURFACE_THRESHOLD:
    solver.step(dt)
    
    p_grid_clipped = np.clip(p_profile['g'], 0.0, 1.0)
    rho_profile['g'] = density_interpolator(p_grid_clipped)
    rho_surface = rho_profile(xi=1).evaluate()['g'][0] * CENTRAL_DENSITY
    
    if iteration % 10 == 0:
        logger.info(f'Time = {solver.sim_time:.2f}, Surface Rho = {rho_surface:.2e}, dt = {dt:.2e}')
    iteration += 1

# --- Post-processing ---
p_profile.change_scales(1)
m_profile.change_scales(1)
rho_profile.change_scales(1)
xi_field.change_scales(1)

radius_km = xi_field['g'] * R0_SCALE / 1e5
pressure_cgs = np.maximum(p_profile['g'] * CENTRAL_PRESSURE, 0)
mass_solar = m_profile['g'] * TOTAL_MASS_GUESS / 1.988416e33
density_cgs = rho_profile['g'] * CENTRAL_DENSITY

surface_idx = np.where(density_cgs < RHO_SURFACE_THRESHOLD)[0]
final_idx = surface_idx[0] if len(surface_idx) > 0 else len(density_cgs) - 1

radius_final = radius_km[:final_idx]
pressure_final = pressure_cgs[:final_idx]
mass_final = mass_solar[:final_idx]
density_final = density_cgs[:final_idx]

logger.info(
    f'Integration complete. Star radius: {radius_final[-1]:.4f} km, '
    f'Total mass: {mass_final[-1]:.4f} M_sun'
)
