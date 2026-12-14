import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from astropy import units as u
from astropy.time import Time
from astropy.coordinates import EarthLocation, GCRS, ITRS, CartesianRepresentation

# ==============================================================================
# 1. CONSTANTS & ORBITAL PARAMETERS
# ==============================================================================
R_E = 6378.137            # Earth radius in kilometers
MU = 398600.4418          # Earth's gravitational constant (km^3 / s^2)

# Constellation size: 6 orbital rings with 6 satellites in each ring (36 total)
NUM_PLANES = 6
SATS_PER_PLANE = 6

# Lowest and highest altitudes of the elliptical orbit above Earth's surface
h_perigee = 300.0         # Closest point to Earth (perigee) in km
h_apogee = 1800.0         # Farthest point from Earth (apogee) in km

# Orbital orientation angles (converted from degrees to radians for numpy math)
INC = np.deg2rad(63.43)          # Critical inclination that keeps the orbit frozen
ARG_PERIGEE = np.deg2rad(270.0)  # 270 deg puts the slow apogee over Europe
MIN_ELEVATION = np.deg2rad(30.0) # Minimum elevation angle above the horizon (30 deg)

# Calculate orbit shape and period using Kepler's laws
r_p = R_E + h_perigee                      # Perigee distance from Earth's center
r_a = R_E + h_apogee                       # Apogee distance from Earth's center
a = (r_p + r_a) / 2.0                      # Semi-major axis (average orbit radius)
ecc = (r_a - r_p) / (r_a + r_p)            # Eccentricity (how stretched the ellipse is)
T_period = 2 * np.pi * np.sqrt(a**3 / MU)  # Time for one full orbit in seconds (~106.19 min)

# Coordinates (latitude, longitude) of the 4 benchmark cities
cities = {
    "Gdansk": (54.35, 18.65),
    "Warsaw": (52.23, 21.01),
    "Munich": (48.10, 11.58),
    "Odesa":  (46.48, 30.72),
}

# Create the list of 36 satellites with their initial angles
satellites = []
for p in range(NUM_PLANES):
    # Rotate each of the 6 orbital rings by 60 deg around Earth
    raan = np.deg2rad(p * (360.0 / NUM_PLANES))
    for s in range(SATS_PER_PLANE):
        # Space the 6 satellites by 60 deg inside each orbital ring
        m0 = np.deg2rad(s * (360.0 / SATS_PER_PLANE))
        satellites.append((raan, m0))


def get_satellite_xyz(raan, initial_angle, dt_sec):
    """
    Computes the 3D position (x, y, z) in km of one satellite in space (GCRS)
    after 'dt_sec' seconds have passed.
    """
    # 1. Calculate mean anomaly M (how far the satellite would move if the orbit were circular)
    n = 2 * np.pi / T_period                        # Average angular speed (rad/s)
    M = (initial_angle + n * dt_sec) % (2 * np.pi)  # Wrap angle back to [0, 2*pi]

    # 2. Solve Kepler's equation (M = E - ecc * sin(E)) iteratively
    # This accounts for the satellite moving faster near perigee and slower near apogee
    E = M
    for _ in range(10):
        E = M + ecc * np.sin(E)

    # 3. Compute the real angle from perigee (nu) and real distance from Earth's center (r)
    nu = 2 * np.arctan2(np.sqrt(1 + ecc) * np.sin(E / 2),
                        np.sqrt(1 - ecc) * np.cos(E / 2))
    r = a * (1 - ecc * np.cos(E))

    # 4. Rotate the 2D flat ellipse into 3D space coordinates (x, y, z)
    u_angle = ARG_PERIGEE + nu  # Total angle measured from the ascending equator crossing
    x = r * (np.cos(raan) * np.cos(u_angle) - np.sin(raan) * np.sin(u_angle) * np.cos(INC))
    y = r * (np.sin(raan) * np.cos(u_angle) + np.cos(raan) * np.sin(u_angle) * np.cos(INC))
    z = r * (np.sin(u_angle) * np.sin(INC))
    return x, y, z


def get_coverage_radius_deg(altitude_km):
    """
    Calculates how wide (in degrees on Earth's surface) a satellite's coverage circle is
    for a user on the ground seeing the satellite at >= 30 degrees elevation.
    """
    r = R_E + altitude_km                               # Satellite distance from Earth's center
    sin_eta = (R_E / r) * np.cos(MIN_ELEVATION)         # Law of sines in the Earth-user-satellite triangle
    eta = np.arcsin(np.clip(sin_eta, -1.0, 1.0))        # Nadir angle at the satellite
    earth_angle = (np.pi / 2.0) - MIN_ELEVATION - eta   # Central Earth angle from sub-satellite point to edge
    return np.rad2deg(earth_angle)                      # Convert radius from radians to degrees


# ==============================================================================
# DRAWING 1: 3D EARTH WITH THE 6 ORBITAL RINGS AND 36 SATELLITES
# ==============================================================================
fig = plt.figure(figsize=(9, 8))
ax = fig.add_subplot(111, projection="3d")  # Enable interactive 3D plot

# Build a 3D grid of points to draw the Earth as a blue sphere
u_sph = np.linspace(0, 2 * np.pi, 40)       # Longitude angles around Earth
v_sph = np.linspace(0, np.pi, 30)           # Latitude angles from North Pole to South Pole
x_earth = R_E * np.outer(np.cos(u_sph), np.sin(v_sph))
y_earth = R_E * np.outer(np.sin(u_sph), np.sin(v_sph))
z_earth = R_E * np.outer(np.ones(np.size(u_sph)), np.cos(v_sph))
ax.plot_surface(x_earth, y_earth, z_earth, color="deepskyblue", alpha=0.35, edgecolor="none")

# Draw each of the 6 elliptical orbital rings in a different color
colors = plt.cm.tab10(np.linspace(0, 1, NUM_PLANES))
orbit_times = np.linspace(0, T_period, 120) # 120 points along one complete orbit
for p in range(NUM_PLANES):
    raan = np.deg2rad(p * (360.0 / NUM_PLANES))
    ox, oy, oz = zip(*[get_satellite_xyz(raan, 0.0, t) for t in orbit_times])
    ax.plot(ox, oy, oz, color=colors[p], linewidth=1.3, alpha=0.8, label=f"Plane {p+1}")

# Draw the 36 satellites as red dots at time t = 0
sx, sy, sz = zip(*[get_satellite_xyz(raan, m0, 0.0) for raan, m0 in satellites])
ax.scatter(sx, sy, sz, color="red", s=35, zorder=5, label="36 Satellites")

# Set equal axis limits so Earth looks like a round sphere instead of stretched
max_lim = r_a * 1.05
ax.set_xlim(-max_lim, max_lim)
ax.set_ylim(-max_lim, max_lim)
ax.set_zlim(-max_lim, max_lim)
ax.set_box_aspect([1, 1, 1])

# Add title, axis labels, and legend, then save and show
ax.set_title("3D View: 36-Satellite Constellation (6 Frozen Elliptical Orbits)")
ax.set_xlabel("X [km]")
ax.set_ylabel("Y [km]")
ax.set_zlabel("Z [km]")
ax.legend(loc="upper right", fontsize=8)
plt.tight_layout()
plt.savefig("drawing1_3d_constellation.png", dpi=150)
plt.show()


# ==============================================================================
# DRAWING 2: EUROPE COVERAGE MAP WITH SATELLITE FOOTPRINTS (ELEV >= 30 DEG)
# ==============================================================================
start_time = Time("2026-12-02 12:00:00", scale="utc")  # Reference simulation start time

def get_ground_positions(dt_min):
    """
    Given elapsed time in minutes (dt_min), returns the latitude, longitude,
    and coverage circle radius (in degrees) for all 36 satellites.
    """
    t = start_time + dt_min * u.min  # Current UTC timestamp
    # Get 3D inertial space coordinates (GCRS) for all 36 satellites
    xs, ys, zs = zip(*[get_satellite_xyz(raan, m0, dt_min * 60.0) for raan, m0 in satellites])
    sat_space = GCRS(CartesianRepresentation(x=xs * u.km, y=ys * u.km, z=zs * u.km), obstime=t)
    # Transform to Earth-rotating coordinates (ITRS) to include Earth's spin
    sat_earth = sat_space.transform_to(ITRS(obstime=t))
    # Convert 3D Earth coordinates into geographic latitude, longitude, and altitude
    loc = EarthLocation.from_geocentric(sat_earth.cartesian.x, sat_earth.cartesian.y, sat_earth.cartesian.z)

    lats = loc.lat.to_value(u.deg)
    lons = loc.lon.to_value(u.deg)
    alts = loc.height.to_value(u.km)
    # Compute the visibility circle radius for each satellite based on its current altitude
    radii_deg = np.array([get_coverage_radius_deg(alt) for alt in alts])
    return lats, lons, radii_deg


# Get satellite ground positions at t = 0 min
lats, lons, radii_deg = get_ground_positions(0)

fig, ax = plt.subplots(figsize=(10, 7))
ax.set_facecolor("#eef6fc")  # Light blue map background

# Draw shaded orange coverage circles (footprints) around each satellite
theta = np.linspace(0, 2 * np.pi, 60)  # 60 points to draw a smooth circle
for lat, lon, rad in zip(lats, lons, radii_deg):
    # Correct horizontal width by cos(latitude) so circles match map projection
    c_lat = lat + rad * np.sin(theta)
    c_lon = lon + (rad / max(np.cos(np.deg2rad(lat)), 0.2)) * np.cos(theta)
    ax.fill(c_lon, c_lat, color="orange", alpha=0.18)          # Shaded coverage zone
    ax.plot(c_lon, c_lat, color="darkorange", linewidth=0.9, alpha=0.6)  # Circle border

# Draw the exact ground-track points directly below each satellite
ax.scatter(lons, lats, color="orangered", s=45, zorder=5, label="Satellites (Ground Track)")

# Plot the 4 benchmark cities as navy stars with labels
for city_name, (clat, clon) in cities.items():
    ax.scatter(clon, clat, color="navy", marker="*", s=160, zorder=6)
    ax.text(clon + 0.7, clat + 0.5, city_name, fontweight="bold", fontsize=10, color="navy")

# Zoom the map window onto Europe
ax.set_xlim(-10, 45)
ax.set_ylim(35, 70)
ax.set_xlabel("Longitude [deg]")
ax.set_ylabel("Latitude [deg]")
ax.set_title("Satellite Coverage Footprints Over Europe (Elevation ≥ 30°)")
ax.grid(True, linestyle="--", alpha=0.5)
ax.legend(loc="lower left")
plt.tight_layout()
plt.savefig("drawing2_europe_footprints.png", dpi=150)
plt.show()


# ==============================================================================
# DRAWING 3: LIVE ANIMATION OF SATELLITES MOVING OVER EUROPE
# ==============================================================================
fig, ax = plt.subplots(figsize=(10, 7))
ax.set_facecolor("#eef6fc")
ax.set_xlim(-10, 45)
ax.set_ylim(35, 70)
ax.set_xlabel("Longitude [deg]")
ax.set_ylabel("Latitude [deg]")
ax.grid(True, linestyle="--", alpha=0.5)

# Draw the 4 fixed cities on the animated map
for city_name, (clat, clon) in cities.items():
    ax.scatter(clon, clat, color="navy", marker="*", s=160, zorder=6)
    ax.text(clon + 0.7, clat + 0.5, city_name, fontweight="bold", fontsize=10, color="navy")

# Create empty plot objects (dots and 36 circle outlines) that will move each frame
scat = ax.scatter([], [], color="orangered", s=45, zorder=5, label="Satellites")
circles = [ax.plot([], [], color="darkorange", linewidth=1.0, alpha=0.7)[0] for _ in range(36)]
title_text = ax.set_title("Live Simulation: t = 0 min")
ax.legend(loc="lower left")

def update(frame):
    """Updates satellite dots and coverage circles every animation frame (2 min step)."""
    dt_min = frame * 2
    lats, lons, radii_deg = get_ground_positions(dt_min)
    # Move satellite dots to their new (lon, lat) coordinates
    scat.set_offsets(np.c_[lons, lats])
    # Redraw all 36 coverage circles around the new positions
    for idx, (lat, lon, rad) in enumerate(zip(lats, lons, radii_deg)):
        c_lat = lat + rad * np.sin(theta)
        c_lon = lon + (rad / max(np.cos(np.deg2rad(lat)), 0.2)) * np.cos(theta)
        circles[idx].set_data(c_lon, c_lat)
    # Update the title clock
    title_text.set_text(f"Live Satellite Motion Over Europe — Time: {dt_min} min ({dt_min/60:.1f} h)")
    return [scat, title_text] + circles

# Run the animation for 60 frames (2 hours of simulated flight) at 150 ms per frame
ani = FuncAnimation(fig, update, frames=60, interval=150, blit=False)
plt.tight_layout()
plt.show()