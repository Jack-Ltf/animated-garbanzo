"""MRR-2 MK12 NetCDF inventory, UTC date split, fuzzy labels and shared windows."""
from __future__ import annotations

import calendar
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy.ndimage import convolve1d
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import expit

STATIONS = ("ICN", "SWN", "SEL")
YEARS = (2021, 2022, 2023)
MONTHS = (6, 7, 8, 9)
SPLITS = ("train", "val", "test")
CHANNELS = ("Ze", "Vr", "PL", "PW", "PS", "PSs", "CS", "CSs")
RAW = ("Ze", "W", "peakVelLeftBorder", "peakVelRightBorder", "leftSlope", "rightSlope")
# a, b, aggregation weight in the original dataset.py sigmoid 1/(1+exp(a*(x-b))).
FUZZY = {"Ze": (0.145, 8.732, 0.518), "PL": (-1.444, 4.646, 0.835),
         "PW": (1.042, 2.148, 0.679), "PS": (-0.277, 10.648, 0.699),
         "CSs": (9.073, 0.648, 0.731)}
CAP = 512
SECONDS_PER_DAY = 86400
CADENCE = 60


def save_json(path, obj):
    with Path(path).open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def write_csv(path, rows, fields):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def date_name(day):
    return str(np.datetime64(int(day), "D"))


def date_split(days, seed=42):
    unique = set(days)
    groups = defaultdict(list)
    for day in sorted(unique):
        groups[date_name(day)[:7]].append(day)
    rng = np.random.default_rng(seed)
    split = {}
    for month in sorted(groups):
        order = rng.permutation(groups[month])
        held = round(len(order) * 0.1)
        parts = np.split(order, [len(order) - 2 * held, len(order) - held])
        for name, part in zip(SPLITS, parts):
            split.update((int(day), name) for day in part)
    sets = [{day for day, s in split.items() if s == name} for name in SPLITS]
    assert set.union(*sets) == unique
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    return split


@dataclass
class Record:
    path: Path
    rel: str
    station: str
    times: np.ndarray
    rows: np.ndarray


def attr_meta(var):
    return {k: str(getattr(var, k)) for k in ("units", "description", "_FillValue",
            "missing_value", "positive", "calendar", "timezone", "scale_factor",
            "add_offset") if k in var.ncattrs()} | {"dimensions": list(var.dimensions)}


def _physical(var):
    arr = np.ma.asarray(var[:], dtype=np.float32).filled(np.nan)
    arr[~np.isfinite(arr)] = np.nan
    return arr.T if var.dimensions == ("range", "time") else arr


def _time(var):
    if var.dimensions != ("time",):
        raise ValueError("time coordinate must be one-dimensional")
    if str(getattr(var, "timezone", "UTC")).upper() not in ("UTC", "GMT", "Z"):
        raise ValueError("unsupported timezone")
    raw = np.ma.asarray(var[:])
    if np.ma.is_masked(raw) or not np.isfinite(raw).all():
        raise ValueError("missing time coordinate")
    units = getattr(var, "units", "")
    cal = getattr(var, "calendar", "standard")
    if cal not in ("standard", "gregorian", "proleptic_gregorian"):
        raise ValueError(f"unsupported calendar {cal}")
    if units == "seconds since 1970-01-01 00:00:00":
        seconds = np.asarray(raw)
    else:
        ts = nc.num2date(raw, units, calendar=cal)
        seconds = nc.date2num(ts, "seconds since 1970-01-01", calendar=cal)
    if not len(seconds) or not np.array_equal(seconds, np.rint(seconds)):
        raise ValueError("missing or subsecond MK12 times")
    return np.asarray(seconds, dtype=np.int64)


def _inspect(ds, station):
    missing = set(("time", "range", "height") + RAW) - set(ds.variables)
    if missing:
        raise ValueError(f"missing required variables {sorted(missing)}")
    if "IMProToo" not in (str(getattr(ds, "history", "")) + str(getattr(ds, "title", ""))):
        raise ValueError("unknown producer; verify W direction before training")
    loc = str(getattr(ds, "location", "")).strip().upper()
    if loc in STATIONS and loc != station:
        raise ValueError(f"location={loc} conflicts with station directory {station}")
    units = ("dbz", "ms^-1", "ms^-1", "ms^-1", "db/(ms^-1)", "db/(ms^-1)")
    for name, unit in zip(RAW + ("height",), units + ("m",)):
        var = ds[name]
        if set(var.dimensions) != {"time", "range"} or len(var.dimensions) != 2:
            raise ValueError(f"{name} unexpected dimensions {var.dimensions}")
        if getattr(var, "units", "").lower().replace(" ", "") != unit:
            raise ValueError(f"{name} unsupported units {getattr(var, 'units', None)}")
    if str(getattr(ds["W"], "positive", "down")).lower() not in ("down", "downward"):
        raise ValueError("W direction conflicts with IMProToo convention")
    coord = np.ma.asarray(ds["range"][:])
    if (coord.ndim != 1 or len(coord) < 5 or np.ma.is_masked(coord)
            or not np.all(np.diff(coord) == 1)):
        raise ValueError("invalid gate coordinate")
    heights = _physical(ds["height"])
    steps = np.diff(heights, axis=1)
    if np.any(steps[np.isfinite(steps)] <= 0):
        raise ValueError("non-increasing height coordinate")
    finite_heights = heights[np.isfinite(heights)]
    if not finite_heights.size:
        raise ValueError("height coordinate entirely missing")
    expected = 150. * np.arange(1,len(coord)+1)
    off_grid = np.any(np.isfinite(heights) & ~np.isclose(heights,expected,atol=.01,rtol=0),axis=1)
    serial = re.search(r"\bDSN\s+(\S+)", str(getattr(ds, "mrrHeader", "")))
    meta = {k: attr_meta(ds[k]) for k in RAW + ("time", "range", "height")}
    extra = dict(gates=len(coord), gate_first=float(coord[0]), gate_last=float(coord[-1]),
                 height_min=float(finite_heights.min()), height_max=float(finite_heights.max()),
                 height_missing=int(heights.size - finite_heights.size),
                 station_attribute=loc, instrument=serial[1] if serial else "")
    return _time(ds["time"]), meta, extra, off_grid


def _iso(second):
    return str(np.datetime64(int(second), "s"))


def _inventory(data_root, run_dir):
    root, out = Path(data_root), Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not root.is_dir():
        raise FileNotFoundError(f"Data root unavailable: {root}")
    paths = sorted(p for p in root.rglob("*") if p.is_file())
    records, manifest, signatures, issues = [], [], [], []
    seen = {s: set() for s in STATIONS}
    coverage = defaultdict(lambda: {"files": set(), "days": set(), "observations": 0})
    first = np.datetime64("1970-01-01", "D")
    valid_days = {int((np.datetime64(f"{y}-{m:02}-{d:02}") - first).astype(int))
                  for y in YEARS for m in MONTHS for d in range(1, calendar.monthrange(y, m)[1] + 1)}
    for i, path in enumerate(paths, 1):
        rel = path.relative_to(root)
        entry = {"file": rel.as_posix()}
        manifest.append(entry)
        try:
            if path.suffix.lower() not in (".nc", ".nc4", ".cdf", ".netcdf"):
                entry.update(status="outside", reason="unrecognized file extension")
                continue
            matches = set(p.upper() for p in rel.parts[:-1]) & set(STATIONS)
            if len(matches) != 1:
                raise ValueError("unrecognized or ambiguous station directory")
            station = matches.pop()
            with nc.Dataset(str(path), "r") as ds:
                times, meta, extra, off_grid = _inspect(ds, station)
            if meta not in signatures:
                signatures.append(meta)
            entry.update(extra, station=station, metadata_schema=signatures.index(meta),
                         first_utc=_iso(times.min()), last_utc=_iso(times.max()),
                         total=len(times), reversed_steps=int(np.sum(np.diff(times) < 0)),
                         rejected_non_150m=int(off_grid.sum()),
                         non_150m_utc=" ".join(_iso(t) for t in times[off_grid]))
            # First physical row wins within a file; lexical relative path wins across files.
            grid_rows = np.flatnonzero(~off_grid)
            unique, relative = np.unique(times[grid_rows], return_index=True)
            rows = grid_rows[relative]
            eligible = np.isin(unique // SECONDS_PER_DAY, list(valid_days))
            retained = np.fromiter((int(t) not in seen[station] for t in unique), bool) & eligible
            selected = unique[retained]
            seen[station].update(selected.tolist())
            entry.update(duplicate_within=len(grid_rows)-len(unique),
                         duplicate_other=int(np.sum(eligible & ~retained)),
                         outside_period_unique=int(np.sum(~eligible)), kept=len(selected),
                         file_irregular_steps=int(np.sum(np.diff(unique) != CADENCE)),
                         status="ok" if len(selected) else "empty", reason="")
            if len(selected):
                records.append(Record(path, rel.as_posix(), station, selected, rows[retained]))
            days, counts = np.unique(selected // SECONDS_PER_DAY, return_counts=True)
            for day, n in zip(days, counts):
                key = station, date_name(day)[:7]
                c = coverage[key]
                c["days"].add(date_name(day))
                c["files"].add(rel.as_posix())
                c["observations"] += int(n)
        except Exception as e:
            entry.update(status="error", reason=f"{type(e).__name__}: {e}")
            issues.append(entry["file"] + ": " + entry["reason"])
        if i % 100 == 0:
            print(f"Inventory {i}/{len(paths)}", flush=True)
    fields = list(dict.fromkeys(k for row in manifest for k in row))
    write_csv(out / "file_manifest.csv", manifest, fields or ["file", "status", "reason"])
    save_json(out / "netcdf_schemas.json", signatures)
    cover = []
    for station in STATIONS:
        for y in YEARS:
            for m in MONTHS:
                mon = f"{y}-{m:02}"
                c = coverage[station, mon]
                cover.append(dict(station=station, month=mon, files=len(c["files"]),
                                  dates=len(c["days"]), observations=c["observations"],
                                  observed_dates=" ".join(sorted(c["days"]))))
    write_csv(out / "coverage.csv", cover, list(cover[0]))
    gaps = []
    for station, times in seen.items():
        ordered = np.array(sorted(times), dtype=np.int64)
        for k in np.flatnonzero(np.diff(ordered) != CADENCE):
            gaps.append(dict(station=station, before=_iso(ordered[k]), after=_iso(ordered[k+1]),
                             seconds=int(ordered[k+1]-ordered[k])))
    write_csv(out / "time_gaps.csv", gaps, ["station", "before", "after", "seconds"])
    if issues or not records:
        raise ValueError(f"Cannot train: {len(issues)} file errors, {len(records)} usable files. "
                         f"See {out / 'file_manifest.csv'}. " + " | ".join(issues[:3]))
    return records


def check_data(data_root, run_dir):
    records = _inventory(data_root, run_dir)
    days = {d for r in records for d in np.unique(r.times // SECONDS_PER_DAY)}
    result = {"files": len(records), "dates": len(days), "observations": sum(len(r.rows) for r in records)}
    print(result, flush=True)
    return result


def smooth_time(field):
    kernel = np.ones(11, dtype=np.float32)
    finite = np.isfinite(field)
    count = convolve1d(finite.astype(np.float32), kernel, axis=0, mode="constant")
    total = convolve1d(np.where(finite, field, 0.), kernel, axis=0, mode="constant")
    return np.divide(total, count, out=np.full_like(total,np.nan), where=count>0)


def spatial_continuity(velocity):
    cs = np.empty_like(velocity)
    for gate in range(velocity.shape[1]):
        center = velocity[:,gate]
        neighbor = velocity[:, max(0,gate-2):gate+3]
        delta = np.abs(neighbor-center[:,None])
        n = np.isfinite(delta).sum(axis=1)
        mean = np.divide(np.nansum(delta,axis=1), n, out=np.full_like(center,np.nan), where=n>0)
        cs[:,gate] = np.clip(1-mean/(np.abs(center)+1e-6), 0, 1)
    return cs


def features(raw):
    ze, w, left, right, ls, rs = raw
    width = right-left
    width[width < 0] = np.nan
    slope = (np.abs(ls)+np.abs(rs))*np.float32(.5)
    cs = spatial_continuity(-w)
    return np.stack((ze,-w,left,width,slope,smooth_time(slope),cs,smooth_time(cs)))


def aggregate(channels):
    out = np.zeros(channels.shape[1:],dtype=np.float64)
    for name, (a,b,w) in FUZZY.items():
        out += w*expit(-a*(channels[CHANNELS.index(name)].astype(np.float64)-b))
    return out/sum(rule[2] for rule in FUZZY.values())


def labels_from_agg(agg, valid, gates):
    usable = valid & np.isfinite(agg)
    labels = np.full(agg.shape,-1,dtype=np.int8)
    labels[usable & (agg<.5)] = 0
    labels[usable & (agg>=.5) & (gates>=21)] = 1
    return labels


def blocks(times):
    boundaries = np.flatnonzero((np.diff(times)!=CADENCE) |
                                (np.diff(times//SECONDS_PER_DAY)!=0))+1
    return np.split(np.arange(len(times)),boundaries)


def file_candidates(record, assignment, counts):
    with nc.Dataset(str(record.path), "r") as ds:
        raw = np.stack([_physical(ds[name])[record.rows] for name in RAW])
    candidates = []
    for block in blocks(record.times):
        split = assignment[int(record.times[block[0]]//SECONDS_PER_DAY)]
        summary = counts[split]
        chans = features(raw[:,block])
        ze_valid = np.isfinite(chans[0])
        agg = aggregate(chans)
        gates = np.arange(chans.shape[-1])
        labels = labels_from_agg(agg, ze_valid, gates)
        summary["observed_centers"] += labels.size
        summary["invalid_Ze"] += int((~ze_valid).sum())
        summary["undetermined_AGG"] += int((ze_valid & ~np.isfinite(agg)).sum())
        summary["excluded_below_gate"] += int((ze_valid & (agg>=.5) & (gates<21)).sum())
        summary["labeled_negative"] += int((labels==0).sum())
        summary["labeled_positive"] += int((labels==1).sum())
        if len(block)<11:
            summary["excluded_window_edge"] += int((labels>=0).sum())
            continue
        interior = labels[5:-5,2:-2]
        summary["excluded_window_edge"] += int((labels>=0).sum()-(interior>=0).sum())
        missing = (~np.isfinite(chans)).sum(axis=0, dtype=np.int16)
        missing = convolve1d(missing,np.ones(11,dtype=np.int16),axis=0,mode="constant")
        missing = convolve1d(missing,np.ones(5,dtype=np.int16),axis=1,mode="constant")
        eligible = missing[5:-5,2:-2]<=176  # 40% of 440 values
        summary["excluded_window_missing"] += int(((interior>=0) & ~eligible).sum())
        windows = sliding_window_view(chans,(11,5),axis=(1,2))
        for y in (0,1):
            t,h = np.where((interior==y) & eligible)
            summary[f"candidate_{y}"] += len(t)
            if len(t):
                candidates.append((split,y,block,windows,t,h))
    return candidates


def select_file(record, assignment, counts, rng):
    candidates = file_candidates(record, assignment, counts)
    for y in (0,1):
        groups = [group for group in candidates if group[1]==y]
        total = sum(len(group[4]) for group in groups)
        if not total:
            continue
        selected = np.sort(rng.choice(total,min(total,CAP),replace=False))
        offset = 0
        for split, _, block, windows, t, h in groups:
            end = offset+len(t)
            local = selected[(selected>=offset) & (selected<end)]-offset
            offset = end
            counts[split][f"capped_{y}"] += len(local)
            if not len(local):
                continue
            x = np.ascontiguousarray(windows[:,t[local],h[local]].transpose(1,0,2,3))
            indices = [(record.rel,record.station,_iso(record.times[b]),int(record.rows[b]),int(gate)+2,y)
                       for b,gate in zip(block[t[local]+5],h[local])]
            yield split,y,x,indices


def normalize(data):
    train = data["train"][0]
    # Per-channel finite mean is the imputation value. Fit std after imputation.
    params = []
    for k,name in enumerate(CHANNELS):
        ref = train[:,k]
        finite = np.isfinite(ref)
        n_finite = int(finite.sum())
        mean = float(ref[finite].mean(dtype=np.float64)) if n_finite else 0.
        var = float(np.square(ref[finite].astype(np.float64)-mean).sum()/ref.size)
        std = float(np.sqrt(var)) if var>0 else 1.
        params.append(dict(channel=name,fill=mean,mean=mean,std=std,n_finite=n_finite,
                           zero_variance=var==0))
        for windows, _ in data.values():
            view = windows[:,k]
            view[~np.isfinite(view)] = mean
            view -= mean
            view /= std
            np.clip(view,-10,10,out=view)
    return params


def prepare(data_root, run_dir, seed=42):
    root = Path(data_root).resolve()
    out = Path(run_dir)
    cache = out/"prepared"
    ready = cache/"ready.json"
    spec = {"data_root": str(root), "seed": seed}
    if ready.exists():
        if json.loads(ready.read_text(encoding="utf-8")) != spec:
            raise ValueError("Prepared arrays belong to a different data root or seed")
        return {name: tuple(np.load(cache/f"{name}_{key}.npy",mmap_mode="c") for key in ("X","y"))
                for name in SPLITS}

    records = _inventory(root,out)
    assignment = date_split([int(day) for r in records
                             for day in np.unique(r.times//SECONDS_PER_DAY)],seed)
    write_csv(out/"date_split.csv",(dict(date=date_name(d),split=s) for d,s in sorted(assignment.items())),
              ["date","split"])
    save_json(out/"pseudo_label_rule.json",dict(channel_order=CHANNELS, coefficients={
        k: dict(a=a,b=b,weight=w) for k,(a,b,w) in FUZZY.items()},threshold=.5,zero_based_min_gate=21))

    rng = np.random.default_rng(seed)
    counts = {name: Counter(dataset_dates=sum(s==name for s in assignment.values())) for name in SPLITS}
    parts = {name: [] for name in SPLITS}
    rows = {name: [] for name in SPLITS}
    for i, record in enumerate(records,1):
        for split,cls,x,index in select_file(record,assignment,counts,rng):
            parts[split].append(x)
            rows[split].extend(index)
        if i%100==0 or i==len(records):
            print(f"Windows {i}/{len(records)}",flush=True)
    data = {}
    for name in SPLITS:
        if not rows[name]:
            raise ValueError(f"No eligible windows in {name}; see file and date audits")
        target = np.array([r[-1] for r in rows[name]],dtype=np.float32)
        kept = np.arange(len(target))
        if name=="train":
            groups = [np.flatnonzero(target==c) for c in (0,1)]
            n = min(map(len,groups))
            if n==0:
                raise ValueError("Training set has only one class after per-file sampling")
            kept = np.sort(np.concatenate([rng.choice(pool,n,replace=False) for pool in groups]))
        x = np.concatenate(parts.pop(name))
        if len(kept)<len(x):
            x = x[kept]
        data[name] = (x,target[kept])
        counts[name].update({f"retained_{c}":int((data[name][1]==c).sum()) for c in (0,1)})
        counts[name]["removed_by_train_balancing"] = len(target)-len(kept)
        fields = ["index","file","station","center_utc","source_row","gate_zero_based","label"]
        write_csv(out/f"samples_{name}.csv",
                  (dict(zip(fields,(i,*rows[name][j]))) for i,j in enumerate(kept)),fields)
    save_json(out/"sample_counts.json",counts)
    print(json.dumps(counts,ensure_ascii=False),flush=True)
    save_json(out/"normalization.json", normalize(data))
    cache.mkdir(exist_ok=True)
    for name,(x,y) in data.items():
        np.save(cache/f"{name}_X.npy",x)
        np.save(cache/f"{name}_y.npy",y)
    tmp = ready.with_suffix(".tmp")
    save_json(tmp,spec)
    tmp.replace(ready)
    return data
