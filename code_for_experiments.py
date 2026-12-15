import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from IPython.display import display
from astropy import units as u
from astropy.time import Time
from astropy.coordinates import (
    EarthLocation, AltAz, GCRS, ITRS, CartesianRepresentation
)


# ==============================================================================
# 1. RUN EXPERIMENT
# ==============================================================================

def set_parameters(num_planes, sats_per_plane):

    # BASIC CONSTANTS & PARAMETERS
    R_E = 6378.137 * u.km
    MU = 398600.4418 * (u.km ** 3 / u.s ** 2)

    NUM_PLANES = num_planes
    SATS_PER_PLANE = sats_per_plane

    h_perigee = 300.0 * u.km
    h_apogee = 1800.0 * u.km

    INC = 63.43 * u.deg
    ARG_PERIGEE = 270.0 * u.deg

    # ORBITAL PARAMETERS
    r_p = R_E + h_perigee
    r_a = R_E + h_apogee

    a = (r_p + r_a) / 2.0
    ecc = (r_a - r_p) / (r_a + r_p)

    T_period = (2 * np.pi * np.sqrt(a ** 3 / MU)).to(u.min)

    # RETURN PARAMETERS
    parameters = {
        "R_E": R_E,
        "MU": MU,
        "NUM_PLANES": NUM_PLANES,
        "SATS_PER_PLANE": SATS_PER_PLANE,
        "h_perigee": h_perigee,
        "h_apogee": h_apogee,
        "INC": INC,
        "ARG_PERIGEE": ARG_PERIGEE,
        "r_p": r_p,
        "r_a": r_a,
        "a": a,
        "ecc": ecc,
        "T_period": T_period
    }

    return parameters

def get_satellite_xyz(p, raan, initial_angle, dt):

    R_E = p["R_E"]
    MU = p["MU"]
    NUM_PLANES = p["NUM_PLANES"]
    SATS_PER_PLANE = p["SATS_PER_PLANE"]
    h_perigee = p["h_perigee"]
    h_apogee = p["h_apogee"]
    INC = p["INC"]
    ARG_PERIGEE = p["ARG_PERIGEE"]
    r_p = p["r_p"]
    r_a = p["r_a"]
    a = p["a"]
    ecc = p["ecc"]
    T_period = p["T_period"]

    n = (2 * np.pi * u.rad) / T_period.to(u.s)

    M = (initial_angle + n * dt).to(u.rad).value % (2 * np.pi)

    # Solve Kepler's equation
    E = M

    for _ in range(10):
        E = M + p["ecc"].value * np.sin(E)

    # True anomaly and orbital radius
    nu = 2 * np.arctan2(
        np.sqrt(1 + p["ecc"].value) * np.sin(E / 2),
        np.sqrt(1 - p["ecc"].value) * np.cos(E / 2)
    )

    r = p["a"] * (1 - p["ecc"] * np.cos(E))

    # Position in 3D space
    u_angle = p["ARG_PERIGEE"] + nu * u.rad

    x = r * (
            np.cos(raan) * np.cos(u_angle)
            - np.sin(raan) * np.sin(u_angle) * np.cos(p["INC"])
    )

    y = r * (
            np.sin(raan) * np.cos(u_angle)
            + np.cos(raan) * np.sin(u_angle) * np.cos(p["INC"])
    )

    z = r * np.sin(u_angle) * np.sin(p["INC"])

    return x, y, z


def get_cities(how):

    grid_points = {}

    if how == "grid":
        latitudes = np.linspace(49.2992, 54.3520, 4)
        longitudes = np.linspace(15.5062, 22.5684, 4)

        for i, lat in enumerate(latitudes):
            for j, lon in enumerate(longitudes):
                point_number = i * 4 + j + 1

                grid_points[f"Point_{point_number}"] = EarthLocation(
                    lat=lat * u.deg,
                    lon=lon * u.deg,
                    height=0 * u.m
                )
    elif how == "rand":
        lat = np.random.uniform(49.2992, 54.3520)
        lon = np.random.uniform(15.5062, 22.5684)

        location = EarthLocation(
            lat=lat * u.deg,
            lon=lon * u.deg,
            height=0 * u.m
        )

        grid_points[f"Random point"] = location
    return grid_points

def get_cities_regular(how, n_points,grdi_size,seed):

    grid_points = {}

    if how == "grid":
        latitudes = np.linspace(49.2992, 54.3520, grdi_size)
        longitudes = np.linspace(15.5062, 22.5684, grdi_size)

        for i, lat in enumerate(latitudes):
            for j, lon in enumerate(longitudes):
                point_number = i * 4 + j + 1

                grid_points[f"Point_{point_number}"] = EarthLocation(
                    lat=lat * u.deg,
                    lon=lon * u.deg,
                    height=0 * u.m
                )
    elif how == "rand":
        rng = np.random.deafult_rng(seed)
        lat = rng.uniform(49.2992, 54.3520,n_points)
        lon = rng.uniform(15.5062, 22.5684,n_points)
        for i (lat,lon) in enumerate(zip(latitudes,longitudes)):
            grid_points[f"Random_{i+1}"] = EarthLocation(
                lat=lat * u.deg,
                lon=lon * u.deg,
                height=0 * u.m
            )

    return grid_points


def do_experiments(p, F):

    # --------------------------------------------------------------------------
    # EXTRACT PARAMETERS
    # --------------------------------------------------------------------------

    R_E = p["R_E"]
    MU = p["MU"]
    NUM_PLANES = p["NUM_PLANES"]
    SATS_PER_PLANE = p["SATS_PER_PLANE"]
    h_perigee = p["h_perigee"]
    h_apogee = p["h_apogee"]
    INC = p["INC"]
    ARG_PERIGEE = p["ARG_PERIGEE"]
    r_p = p["r_p"]
    r_a = p["r_a"]
    a = p["a"]
    ecc = p["ecc"]
    T_period = p["T_period"]

    # --------------------------------------------------------------------------
    # CREATE SATELLITE CONSTELLATION
    # --------------------------------------------------------------------------

    satellites = []

    for plane in range(NUM_PLANES):

        raan = (plane * 360.0 / NUM_PLANES) * u.deg

        for sat in range(SATS_PER_PLANE):
            start_angle = (
                sat * (360.0 / SATS_PER_PLANE)
                + plane * F * (360.0 / NUM_PLANES / SATS_PER_PLANE)
            ) * u.deg

            satellites.append((raan, start_angle))

    # --------------------------------------------------------------------------
    # DEFINE CITIES
    # --------------------------------------------------------------------------

    cities = get_cities("rand")

    # --------------------------------------------------------------------------
    # SIMULATE 24 HOURS
    # --------------------------------------------------------------------------

    start_time = Time("2026-12-02 00:00:00", scale="utc")

    minutes = np.arange(0, 24 * 60, 2)
    times = start_time + minutes * u.min

    MIN_ELEVATION = 30.0

    visible_sats = {
        name: np.zeros(len(times))
        for name in cities
    }

    for step, current_time in enumerate(times):

        dt = (current_time - start_time).to(u.s)

        # Calculate positions of all satellites
        xs, ys, zs = [], [], []

        for raan, start_angle in satellites:
            x, y, z = get_satellite_xyz(
                p, raan, start_angle, dt
            )

            xs.append(x)
            ys.append(y)
            zs.append(z)

        # Transform positions to GCRS
        sat_space = GCRS(
            CartesianRepresentation(
                x=u.Quantity(xs),
                y=u.Quantity(ys),
                z=u.Quantity(zs)
            ),
            obstime=current_time
        )

        # Transform to Earth-fixed coordinates
        sat_earth = sat_space.transform_to(
            ITRS(obstime=current_time)
        )

        # Calculate visibility from each city
        for city_name, location in cities.items():
            sky_frame = AltAz(
                obstime=current_time,
                location=location
            )

            sat_sky = sat_earth.transform_to(sky_frame)

            visible_sats[city_name][step] = np.sum(
                sat_sky.alt.deg >= MIN_ELEVATION
            )

    # --------------------------------------------------------------------------
    # RETURN RESULTS
    # --------------------------------------------------------------------------

    return {
        "F": F,
        "cities": cities,
        "times": times,
        "minutes": minutes,
        "visible_sats": visible_sats,
        "T_period": T_period,
        "MIN_ELEVATION": MIN_ELEVATION
    }

# ==============================================================================
# 2. PRINT AND VISUALIZE RESULTS
# ==============================================================================

def print_results(results):
    F = results["F"]
    cities = results["cities"]
    times = results["times"]
    minutes = results["minutes"]
    visible_sats = results["visible_sats"]
    T_period = results["T_period"]
    MIN_ELEVATION = results["MIN_ELEVATION"]

    print(f"\n========== RESULTS FOR F = {F} ==========")
    print(f"Orbital period: {T_period:.2f}")

    # --------------------------------------------------------------------------
    # COVERAGE SUMMARY
    # --------------------------------------------------------------------------

    print("\n--- 24-HOUR COVERAGE RESULTS ---")

    for city_name in cities:
        coverage_pct = 100.0 * np.mean(
            visible_sats[city_name] >= 1
        )

        print(f"{city_name:8s}: {coverage_pct:.1f}% covered")

    # --------------------------------------------------------------------------
    # PLOT TIMELINE
    # --------------------------------------------------------------------------

    hours = minutes / 60.0

    fig, axes = plt.subplots(
        len(cities), 1,
        figsize=(12, 8),
        sharex=True
    )

    for ax, city_name in zip(axes, cities):
        coverage_pct = 100.0 * np.mean(
            visible_sats[city_name] >= 1
        )

        ax.plot(
            hours,
            visible_sats[city_name],
            color="darkorange"
        )

        ax.fill_between(
            hours,
            visible_sats[city_name],
            color="darkorange",
            alpha=0.3
        )

        ax.set_ylabel("Visible Sats")

        ax.set_title(
            f"{city_name} - Coverage: {coverage_pct:.1f}%"
        )

        ax.set_ylim(0, 4)
        ax.grid(True, alpha=0.4)

    axes[-1].set_xlabel("Time (Hours)")
    plt.suptitle(f"Satellite Visibility - Walker F = {F}")
    plt.tight_layout()
    plt.show()

    # --------------------------------------------------------------------------
    # FIND COVERAGE GAPS
    # --------------------------------------------------------------------------

    gaps = []
    STEP_MINUTES = 2

    for city_name in cities:

        no_coverage = visible_sats[city_name] < 1

        in_gap = False

        for i, missing in enumerate(no_coverage):

            if missing and not in_gap:

                gap_start = i
                in_gap = True

            elif not missing and in_gap:

                gap_end = i - 1

                gaps.append({
                    "City": city_name,
                    "Start": times[gap_start].strftime("%H:%M"),
                    "End": (
                            times[gap_end] + STEP_MINUTES * u.min
                    ).strftime("%H:%M"),
                    "Duration [min]": (
                                              gap_end - gap_start + 1
                                      ) * STEP_MINUTES
                })

                in_gap = False

        # Handle a gap continuing until the end of simulation
        if in_gap:
            gap_end = len(times) - 1

            gaps.append({
                "City": city_name,
                "Start": times[gap_start].strftime("%H:%M"),
                "End": (
                        times[gap_end] + STEP_MINUTES * u.min
                ).strftime("%H:%M"),
                "Duration [min]": (
                                          gap_end - gap_start + 1
                                  ) * STEP_MINUTES
            })

    # --------------------------------------------------------------------------
    # TOP 10 LONGEST COVERAGE GAPS FOR EACH CITY
    # --------------------------------------------------------------------------

    df_gaps = pd.DataFrame(gaps)

    if df_gaps.empty:
        top_gaps = pd.DataFrame(
            columns=["City", "Rank", "Start", "End", "Duration [min]"]
        )

    else:
        top_gaps = (
            df_gaps
            .sort_values(
                by=["City", "Duration [min]"],
                ascending=[True, False]
            )
            .groupby("City")
            .head(10)
            .copy()
        )

        top_gaps["Rank"] = top_gaps.groupby("City").cumcount() + 1

        top_gaps["Duration [min]"] = (
            top_gaps["Duration [min]"].astype(int)
        )

        top_gaps = top_gaps[
            ["City", "Rank", "Start", "End", "Duration [min]"]
        ].reset_index(drop=True)

    # Display results
    print("\n--- TOP 10 LONGEST COVERAGE GAPS ---")
    display(top_gaps)

