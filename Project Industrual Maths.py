import numpy as np
import matplotlib.pyplot as plt

# Astropy libraries
from astropy import units as u
from astropy.time import Time
from astropy.coordinates import EarthLocation, AltAz, GCRS, ITRS, CartesianRepresentation

# ==============================================================================
# 1. BASIC CONSTANTS & PARAMETERS
# ==============================================================================
R_E = 6378.137 * u.km             # Earth radius
MU = 398600.4418 * (u.km**3 / u.s**2)  # Earth's gravitational parameter

# Constellation setup
NUM_PLANES = 6                    # 6 orbital planes (6 orbitas)
SATS_PER_PLANE = 6                # 6 satellites per plane

#Alturas minima y maxima de la orbita eliptica sobre europa
h_perigee = 300.0 * u.km          # Lowest altitude (perigee)
h_apogee = 1800.0 * u.km          # Highest altitude (apogee)
#La inclinación crítica para que la órbita quede "congelada" y no gire sola
INC = 63.43 * u.deg               # Critical frozen orbit inclination
#Dato añadido: Poner 270º obliga a que el punto más bajo (perigeo) esté en el sur y el punto más alto
# y lento (apogeo) quede justo arriba en el norte, sobre Europa
ARG_PERIGEE = 270.0 * u.deg       # 270 deg puts the slow apogee over Europe

#Fórmulas para calcular la forma y el tiempo de la órbita:
# Calculate semi-major axis (a), eccentricity (ecc), and orbital period (T)
r_p = R_E + h_perigee
r_a = R_E + h_apogee
a = (r_p + r_a) / 2.0 # mayor semiaxes (semieje mayor)
ecc = (r_a - r_p) / (r_a + r_p) #eccentricity (como de aplastada está al órbita)

#3ª Ley de Kepler. Calcula cuántos segundos tarda un satélite en dar una vuelta entera y con .to(u.min) lo pasa automáticamente a minutos
T_period = (2 * np.pi * np.sqrt(a**3 / MU)).to(u.min) #3ª KEPLER: how many seconds it takes a satellite for one round
print(f"Real orbital period: {T_period:.2f} (AI claimed 110.00 min)")


# ==============================================================================
# 2. FUNCTION TO COMPUTE SATELLITE 3D POSITION IN SPACE (GCRS)
# ==============================================================================

#tú le dices qué satélite es y cuánto tiempo ha pasado (dt), y la función te devuelve sus coordenadas exactas (x, y, z) en el espacio
#raan: Ein which orbit the satellite is
#initial_angle: in which parte of the orbit the satellite started in second 0
#dt: how many seconds passed since the simulation started
def get_satellite_xyz(raan, initial_angle, dt):
    """
    Calculates the (x, y, z) position of a satellite in space after 'dt' seconds.
    """
    # 1. Mean anomaly (angle along the orbit)
    # (velocidad angular media): Es dividir una vuelta entera (2pi radianes) entre lo que tarda en dar una vuelta (T_period)
    n = (2 * np.pi * u.rad) / T_period.to(u.s) #angular mean velocity
    #(anomalía media): Multiplica esa velocidad por el tiempo dt y le suma el ángulo inicial.
    # El % (2 * np.pi) sirve para que, si da más de una vuelta (> 360º), vuelva a empezar desde 0
    M = (initial_angle + n * dt).to(u.rad).value % (2 * np.pi) #mean anomaly: multiply velocity by time and add initial angle

    # Since the orbit is not a perfect circle, the satellite has not always constant velocity (M).
    # For calculating the real position in the orbit we solve the Keplet Equation
    # 2. Solve Kepler's equation (M = E - ecc * sin(E))
    E = M
    for _ in range(10):
        E = M + ecc.value * np.sin(E)

    # 3. True anomaly (nu) and distance from Earth's center (r)
    nu = 2 * np.arctan2(np.sqrt(1 + ecc) * np.sin(E / 2),
                        np.sqrt(1 - ecc) * np.cos(E / 2)) #(anomalía verdadera): El ángulo real donde está el satélite medido desde el punto más bajo (perigeo).
    r = a * (1 - ecc * np.cos(E))

    # 4. Position inside the tilted orbital plane -> 3D space coordinates (Pasar del óvalo plano al espacio 3D)
    u_angle = ARG_PERIGEE + nu #ángulo total que ha recorrido el satélite dentro de su óvalo contado desde que cruzó el ecuador de la Tierra hacia el norte
    x = r * (np.cos(raan) * np.cos(u_angle) - np.sin(raan) * np.sin(u_angle) * np.cos(INC))
    y = r * (np.sin(raan) * np.cos(u_angle) + np.cos(raan) * np.sin(u_angle) * np.cos(INC))
    z = r * (np.sin(u_angle) * np.sin(INC))

    return x, y, z


# ==============================================================================
# 3. CREATE THE 36 SATELLITES & DEFINE CITIES WITH ASTROPY
# ==============================================================================
satellites = [] #Aquí iremos metiendo las coordenadas iniciales y la órbita en la que va a estar cada uno de los 36 satélites que se van a simular
for plane in range(NUM_PLANES):
    # Space the 6 planes evenly around Earth (every 60 deg)
    #dividimos 3601 entre los 6 planos (601). Al multiplicar por el número de plano actual (plane),
    # cada órbita se coloca en una orientación diferente espaciándose equitativamente
    raan = (plane * (360.0 / NUM_PLANES)) * u.deg #orbital orientation: each orbit is equispaced
    for sat in range(SATS_PER_PLANE):
        # Space the 6 satellites evenly in each plane (every 60 deg)
        start_angle = (sat * (360.0 / SATS_PER_PLANE)) * u.deg #initial position of ech satellite
        satellites.append((raan, start_angle))

# Define the 4 benchmark cities using Astropy's EarthLocation
cities = {
    "Gdansk": EarthLocation(lat=54.35 * u.deg, lon=18.65 * u.deg, height=0 * u.m),
    "Warsaw": EarthLocation(lat=52.23 * u.deg, lon=21.01 * u.deg, height=0 * u.m),
    "Munich": EarthLocation(lat=48.10 * u.deg, lon=11.58 * u.deg, height=0 * u.m),
    "Odesa":  EarthLocation(lat=46.48 * u.deg, lon=30.72 * u.deg, height=0 * u.m),
}


# ==============================================================================
# 4. SIMULATE 24 HOURS USING ASTROPY COORDINATE FRAMES
# ==============================================================================
#Fixed hour that the experiment starts
start_time = Time("2026-12-02 00:00:00", scale="utc")

# Simulate 24 hours in steps of 2 minutes (720 steps)
minutes = np.arange(0, 24 * 60, 2)
times = start_time + minutes * u.min
MIN_ELEVATION = 30.0  # Minimum required elevation angle (degrees)

# Store how many satellites are visible (> 30 deg) at each time step
#Crea una "hoja de registro" (un diccionario con 4 listas de 720 ceros, una por ciudad).
# Aquí iremos apuntando cuántos satélites visibles hay en cada momento del día
visible_sats = {name: np.zeros(len(times)) for name in cities}

for step, current_time in enumerate(times):
    dt = (current_time - start_time).to(u.s)

    # Get (x, y, z) in space for all 36 satellites
    xs, ys, zs = [], [], []
    for raan, start_angle in satellites:
        x, y, z = get_satellite_xyz(raan, start_angle, dt)
        xs.append(x)
        ys.append(y)
        zs.append(z)

    # Put all 36 positions into Astropy's space frame (GCRS)
    #Mete las coordenadas (x, y, z) de los 36 satélites en el sistema de referencia del espacio exterior (GCRS).
    # En este sistema, las órbitas están quietas en el espacio mientras la Tierra gira por debajo
    sat_space = GCRS(
        CartesianRepresentation(x=u.Quantity(xs), y=u.Quantity(ys), z=u.Quantity(zs)),
        obstime=current_time
    )

    # Transform to Earth-rotating coordinates (ITRS) using Astropy
    #convierte las coordenadas del espacio al sistema ITRS, que es un sistema pegado a la superficie de la Tierra que gira con ella
    sat_earth = sat_space.transform_to(ITRS(obstime=current_time))

    # Check how high each satellite is in the sky (AltAz frame) for each city
    for city_name, location in cities.items(): #Recorre nuestras 4 ciudades una a una
        # "punto de vista" de una persona parada en esa ciudad mirando hacia arriba en esa hora exacta
        sky_frame = AltAz(obstime=current_time, location=location)
        sat_sky = sat_earth.transform_to(sky_frame) #Traduce la posición de los 36 satélites al cielo local de esa ciudad

        # Count satellites with elevation (altitude) >= 30 degrees
        #Compara los 36 ángulos con 30.0 grados, suma cuántos satélites cumplen >= 30°
        # y guarda ese número en nuestra hoja de registro para esa ciudad y ese minuto
        visible_sats[city_name][step] = np.sum(sat_sky.alt.deg >= MIN_ELEVATION)

# Print summary results
print("\n--- 24-HOUR COVERAGE RESULTS (ELEVATION >= 30 deg) ---")
for city_name in cities:
    #revisa en qué instantes del día hubo al menos 1 satélite visible (True = 1, False = 0).
    # np.mean(...) calcula la proporción de tiempo con señal y * 100.0 lo convierte en porcentaje
    coverage_pct = 100.0 * np.mean(visible_sats[city_name] >= 1)
    print(f"{city_name:8s}: {coverage_pct:.1f}% of the day covered")


# ==============================================================================
# 5. PLOT TIMELINE (0 TO 24 HOURS)
# ==============================================================================
hours = minutes / 60.0 #turns minutes into hours
fig, axes = plt.subplots(len(cities), 1, figsize=(10, 7), sharex=True)

for ax, city_name in zip(axes, cities):
    ax.plot(hours, visible_sats[city_name], color="darkorange")
    ax.fill_between(hours, visible_sats[city_name], color="darkorange", alpha=0.3)
    ax.set_ylabel("Visible Sats")
    ax.set_title(f"{city_name} - Coverage: {100.0 * np.mean(visible_sats[city_name] >= 1):.1f}%")
    ax.set_ylim(0, 4)
    ax.grid(True, alpha=0.4)

axes[-1].set_xlabel("Time (Hours from 0 to 24)")
plt.tight_layout()
plt.show()