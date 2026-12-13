"""
MRR-2 interference line and precipitation sample statistics
Based on: Kim & Lee (2024), Remote Sensing, 16, 3965
"A Fuzzy-Logic-Based Approach for Eliminating Interference Lines in MRR-2"

Data structure: D:\\LTF\\MK12\\{ICN,SEL,SWN}\\{2021,2022,2023}\\*.nc
"""

import os
import glob
import numpy as np
import netCDF4 as nc
from scipy.ndimage import uniform_filter1d
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 1. Path configuration (adjust as needed)
# ============================================================
BASE_DIR = r"D:\LTF\MK12"          # Root directory for MK12-processed data
SITES    = ["ICN", "SEL", "SWN"]
YEARS    = ["2021", "2022", "2023"]

# ============================================================
# 2. Fuzzy membership function parameters (Table 2 of the paper)
# ============================================================
MF_PARAMS = {
    # variable : (a, b)        MF(x) = 1 / (1 + exp(a*(x - b)))
    "Ze" :  ( 0.145,  8.732),
    "Vr" :  (-0.700,  6.083),
    "PL" :  (-1.444,  4.646),
    "PW" :  ( 1.042,  2.148),
    "PS" :  (-0.277, 10.648),
    "PSs":  (-0.297,  9.421),
    "CS" :  (10.701,  0.736),
    "CSs":  ( 9.073,  0.648),
}

# Weights (Table 3 of the paper)
WEIGHTS = {
    "Ze" : 0.518, "Vr" : 0.475,
    "PL" : 0.835, "PW" : 0.679,
    "PS" : 0.699, "PSs": 0.614,
    "CS" : 0.784, "CSs": 0.731,
}

# AGG threshold: >= 0.5 -> interference line
AGG_THRESHOLD = 0.5

# ============================================================
# 3. Membership functions
# ============================================================
def membership_function(x, a, b):
    """Sigmoid membership function; higher values indicate a higher likelihood of interference."""
    return 1.0 / (1.0 + np.exp(a * (x - b)))


def compute_AGG(mf_vals, weights):
    """Weighted aggregation (Equation 3)."""
    w_sum   = sum(weights[k] for k in mf_vals)
    agg_sum = sum(mf_vals[k] * weights[k] for k in mf_vals)
    return agg_sum / w_sum


# ============================================================
# 4. Compute AGG from a single nc file
# ============================================================
def inspect_nc_variables(filepath):
    """Print the variables in an nc file for debugging."""
    with nc.Dataset(filepath, "r") as ds:
        print(f"\n=== {os.path.basename(filepath)} variables ===")
        for v in ds.variables:
            var = ds.variables[v]
            print(f"  {v:20s}  shape={var.shape}  dims={var.dimensions}")


def load_mk12_vars(ds):
    """
    Read the required variables from an MK12 NetCDF file.
    Standard MK12 output variable names: Ze / W / sigma (or SW / spectral_width, etc.)
    and Doppler spectral peak parameters, if available.
    Return a dict with keys standardized to the symbols used in the paper.
    """
    # ---------- Candidate variable name mappings ----------
    # (Candidates are ordered by priority; use the first match.)
    name_map = {
        "Ze" :  ["Ze", "ze", "Z", "reflectivity", "DBZ"],
        "Vr" :  ["W",  "w", "Vr", "vr", "doppler_velocity", "mean_doppler_velocity"],
        "SW" :  ["sigma", "SW", "sw", "spectrum_width", "spectral_width"],
        "PL" :  ["PL", "pl", "left_peak", "peak_left_boundary"],
        "PW" :  ["PW", "pw", "peak_width"],
        "PS" :  ["PS", "ps", "peak_slope"],
        "PSs":  ["PSs","pss","smooth_peak_slope"],
        "CS" :  ["CS", "cs", "spatial_continuity"],
        "CSs":  ["CSs","css","smooth_spatial_continuity"],
        "AGG":  ["AGG","agg","aggregate","interference_flag"],
    }

    result = {}
    avail  = list(ds.variables.keys())

    for key, candidates in name_map.items():
        for c in candidates:
            if c in avail:
                data = ds.variables[c][:]
                # Handle masked arrays consistently
                if hasattr(data, "filled"):
                    data = data.filled(np.nan)
                result[key] = data.astype(np.float32)
                break

    return result


def compute_spatial_continuity(vr_2d, window_space=5):
    """
    Spatial continuity CS (Table 1 of the paper):
    Count valid grid points within 5 adjacent range gates and normalize to [0,1].
    Input:  vr_2d  shape = (time, height)
    Output: cs     shape = (time, height)
    """
    valid = (~np.isnan(vr_2d)).astype(np.float32)   # 1=valid, 0=invalid
    # Sum over a sliding window along the height axis, then divide by the window size
    cs = np.zeros_like(vr_2d)
    half = window_space // 2
    for h in range(vr_2d.shape[1]):
        lo = max(0, h - half)
        hi = min(vr_2d.shape[1], h + half + 1)
        cs[:, h] = valid[:, lo:hi].sum(axis=1) / window_space
    return cs


def smooth_time(arr_2d, window_time=11):
    """Apply uniform smoothing along time (window = 11 one-minute samples)."""
    # Replace NaNs with zeros before applying uniform_filter1d
    mask = np.isnan(arr_2d)
    tmp  = np.where(mask, 0.0, arr_2d)
    cnt  = (~mask).astype(np.float32)
    s_tmp = uniform_filter1d(tmp, window_time, axis=0, mode="nearest")
    s_cnt = uniform_filter1d(cnt, window_time, axis=0, mode="nearest")
    with np.errstate(invalid="ignore"):
        out = np.where(s_cnt > 0, s_tmp / s_cnt, np.nan)
    return out


def compute_peak_vars_from_spectrum(ds_vars):
    """
    Compute PL/PW/PS if the nc file contains Doppler spectrum data.
    Otherwise, use approximate proxies derived from Vr and SW.
    """
    # Return immediately if PL/PW/PS are already available
    if all(k in ds_vars for k in ("PL","PW","PS")):
        return ds_vars

    # Compute approximate proxies
    # PL ~ Vr (approximate the left boundary using Doppler velocity)
    # PW ~ SW (approximate peak width using spectral width)
    # PS cannot be computed exactly; approximate it using the Ze/PW ratio
    if "Vr" in ds_vars:
        ds_vars["PL"] = np.abs(ds_vars["Vr"])        # Approximate left boundary
    if "SW" in ds_vars:
        ds_vars["PW"] = ds_vars["SW"]                 # Approximate peak width
    if "Ze" in ds_vars and "SW" in ds_vars:
        with np.errstate(divide="ignore", invalid="ignore"):
            # PS: use the Ze dynamic range / PW as a slope proxy
            ze_lin = 10 ** (ds_vars["Ze"] / 10.0)
            ds_vars["PS"] = np.where(ds_vars["SW"] > 0,
                                      ze_lin / (ds_vars["SW"] + 1e-6),
                                      np.nan)
            # Clip to a reasonable range
            ds_vars["PS"] = np.clip(ds_vars["PS"], 0, 50)
    return ds_vars


def process_file(filepath, verbose=False):
    """
    Read a single nc file and return:
      n_interference  : Number of interference line samples (int)
      n_precipitation : Number of precipitation samples (int)
      n_total_valid   : Total number of valid samples (int)
    """
    try:
        with nc.Dataset(filepath, "r") as ds:
            dvars = load_mk12_vars(ds)

        if not dvars:
            return 0, 0, 0

        # ---- Case A: the file already contains AGG (previously processed) ----
        if "AGG" in dvars:
            agg = dvars["AGG"]
            valid_mask = ~np.isnan(agg)
            n_int  = int(np.sum(valid_mask & (agg >= AGG_THRESHOLD)))
            n_pre  = int(np.sum(valid_mask & (agg <  AGG_THRESHOLD)))
            return n_int, n_pre, n_int + n_pre

        # ---- Case B: recompute AGG from MK12 output variables ----
        if "Ze" not in dvars or "Vr" not in dvars:
            if verbose:
                print(f"  [SKIP] {filepath}: missing Ze or Vr")
            return 0, 0, 0

        dvars = compute_peak_vars_from_spectrum(dvars)

        Ze = dvars["Ze"]    # (time, height)
        Vr = dvars["Vr"]

        # Valid data mask (neither Ze nor Vr is NaN)
        valid_mask = (~np.isnan(Ze)) & (~np.isnan(Vr))

        # ---- Compute spatial / temporal continuity ----
        cs  = compute_spatial_continuity(Vr, window_space=5)
        css = smooth_time(cs,  window_time=11)

        # ---- Smooth the variables ----
        ps  = dvars.get("PS",  np.full_like(Ze, np.nan))
        pss = smooth_time(ps, window_time=11)

        # ---- Compute each membership function value ----
        mf_vals = {}
        for var_key, (a, b) in MF_PARAMS.items():
            if var_key == "Ze":
                x = Ze
            elif var_key == "Vr":
                x = np.abs(Vr)
            elif var_key == "PL":
                x = dvars.get("PL", np.full_like(Ze, np.nan))
            elif var_key == "PW":
                x = dvars.get("PW", np.full_like(Ze, np.nan))
            elif var_key == "PS":
                x = ps
            elif var_key == "PSs":
                x = pss
            elif var_key == "CS":
                x = cs
            elif var_key == "CSs":
                x = css
            else:
                continue

            mf_vals[var_key] = membership_function(x, a, b)

        # Exclude all-NaN variables from the weighted aggregation
        available_keys = [k for k in mf_vals
                          if not np.all(np.isnan(mf_vals[k]))]

        if not available_keys:
            return 0, 0, 0

        # ---- Weighted aggregation ----
        w_sum   = sum(WEIGHTS[k] for k in available_keys)
        agg = np.zeros_like(Ze)
        for k in available_keys:
            val = mf_vals[k]
            val = np.where(np.isnan(val), 0.0, val)
            agg += val * WEIGHTS[k]
        agg /= w_sum

        # ---- Count samples ----
        n_int = int(np.sum(valid_mask & (agg >= AGG_THRESHOLD)))
        n_pre = int(np.sum(valid_mask & (agg <  AGG_THRESHOLD)))
        return n_int, n_pre, n_int + n_pre

    except Exception as e:
        if verbose:
            print(f"  [ERROR] {filepath}: {e}")
        return 0, 0, 0


# ============================================================
# 5. Main program: iterate over all sites / years / files
# ============================================================
def main():
    print("=" * 65)
    print("  MRR-2 interference line vs precipitation sample statistics")
    print("  Based on Kim & Lee (2024), Remote Sensing, 16, 3965")
    print("=" * 65)

    # ---- Inspect the variable structure of the first file ----
    first_file = None
    for site in SITES:
        for year in YEARS:
            pattern = os.path.join(BASE_DIR, site, year, "*.nc")
            files = sorted(glob.glob(pattern))
            if files:
                first_file = files[0]
                break
        if first_file:
            break

    if first_file:
        print(f"\n[DIAGNOSTIC] Inspecting variables in the first file: {first_file}")
        inspect_nc_variables(first_file)
    else:
        print(f"\n[WARN] No .nc files found under {BASE_DIR}. Please check the path.")
        return

    print("\n" + "-" * 65)
    print(f"{'Site':<6} {'Year':<6} {'Files':>6} {'Interference':>12} {'Precip.':>12} {'Valid total':>12} {'Interf.%':>9}")
    print("-" * 65)

    # ---- Aggregate statistics ----
    grand_int = 0
    grand_pre = 0
    grand_tot = 0

    site_totals = {}   # site -> (int, pre, tot)
    year_totals = {}   # year -> (int, pre, tot)

    for site in SITES:
        s_int = s_pre = s_tot = 0
        for year in YEARS:
            folder  = os.path.join(BASE_DIR, site, year)
            pattern = os.path.join(folder, "*.nc")
            files   = sorted(glob.glob(pattern))
            n_files = len(files)

            y_int = y_pre = y_tot = 0
            for f in files:
                fi, fp, ft = process_file(f)
                y_int += fi
                y_pre += fp
                y_tot += ft

            pct = (y_int / y_tot * 100) if y_tot > 0 else 0.0
            print(f"{site:<6} {year:<6} {n_files:>6,} {y_int:>12,} {y_pre:>12,} {y_tot:>12,} {pct:>8.2f}%")

            s_int += y_int; s_pre += y_pre; s_tot += y_tot
            year_totals[year] = (
                year_totals.get(year,(0,0,0))[0] + y_int,
                year_totals.get(year,(0,0,0))[1] + y_pre,
                year_totals.get(year,(0,0,0))[2] + y_tot,
            )

        site_totals[site] = (s_int, s_pre, s_tot)
        grand_int += s_int; grand_pre += s_pre; grand_tot += s_tot
        pct = (s_int / s_tot * 100) if s_tot > 0 else 0.0
        print(f"{'':6} {'Subtotal':<6} {'':>6} {s_int:>12,} {s_pre:>12,} {s_tot:>12,} {pct:>8.2f}%")
        print("-" * 65)

    # ---- Overall summary ----
    pct = (grand_int / grand_tot * 100) if grand_tot > 0 else 0.0
    print(f"\n{'Grand total':<12} {grand_int:>12,} {grand_pre:>12,} {grand_tot:>12,} {pct:>8.2f}%")

    # ---- Summary by site ----
    print("\n--- Summary by site ---")
    print(f"{'Site':<8} {'Interference':>12} {'Precip.':>12} {'Total':>12} {'Interf.%':>9}")
    for s in SITES:
        si, sp, st = site_totals[s]
        p = (si/st*100) if st > 0 else 0.0
        print(f"{s:<8} {si:>12,} {sp:>12,} {st:>12,} {p:>8.2f}%")

    # ---- Summary by year ----
    print("\n--- Summary by year ---")
    print(f"{'Year':<8} {'Interference':>12} {'Precip.':>12} {'Total':>12} {'Interf.%':>9}")
    for y in YEARS:
        yi, yp, yt = year_totals.get(y, (0,0,0))
        p = (yi/yt*100) if yt > 0 else 0.0
        print(f"{y:<8} {yi:>12,} {yp:>12,} {yt:>12,} {p:>8.2f}%")

    # ---- Save results to CSV ----
    csv_path = os.path.join(BASE_DIR, "sample_statistics.csv")
    try:
        import csv
        rows = []
        for site in SITES:
            for year in YEARS:
                folder  = os.path.join(BASE_DIR, site, year)
                pattern = os.path.join(folder, "*.nc")
                files   = sorted(glob.glob(pattern))
                y_int = y_pre = y_tot = 0
                for f in files:
                    fi, fp, ft = process_file(f)
                    y_int += fi; y_pre += fp; y_tot += ft
                pct = (y_int/y_tot*100) if y_tot>0 else 0.0
                rows.append([site, year, len(files), y_int, y_pre, y_tot, round(pct,2)])

        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Site","Year","Files","Interference samples","Precipitation samples","Total valid samples","Interference fraction (%)"])
            w.writerows(rows)
            w.writerow([])
            w.writerow(["Grand total","",
                        sum(r[2] for r in rows),
                        sum(r[3] for r in rows),
                        sum(r[4] for r in rows),
                        sum(r[5] for r in rows),
                        round(sum(r[3] for r in rows)/sum(r[5] for r in rows)*100,2)
                        if sum(r[5] for r in rows) > 0 else 0])
        print(f"\n[DONE] Results saved to: {csv_path}")
    except Exception as e:
        print(f"\n[WARN] Failed to save CSV: {e}")


if __name__ == "__main__":
    main()
