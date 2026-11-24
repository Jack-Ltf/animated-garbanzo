"""
MRR-2 干扰线与降水样本统计脚本
基于论文：Kim & Lee (2024), Remote Sensing, 16, 3965
"A Fuzzy-Logic-Based Approach for Eliminating Interference Lines in MRR-2"

数据结构：D:\\LTF\\MK12\\{ICN,SEL,SWN}\\{2021,2022,2023}\\*.nc
"""

import os
import glob
import numpy as np
import netCDF4 as nc
from scipy.ndimage import uniform_filter1d
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# ① 路径配置（按需修改）
# ============================================================
BASE_DIR = r"D:\LTF\MK12"          # MK12 处理后数据根目录
SITES    = ["ICN", "SEL", "SWN"]
YEARS    = ["2021", "2022", "2023"]

# ============================================================
# ② 模糊隶属函数参数（来自论文 Table 2）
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

# 权重（来自论文 Table 3）
WEIGHTS = {
    "Ze" : 0.518, "Vr" : 0.475,
    "PL" : 0.835, "PW" : 0.679,
    "PS" : 0.699, "PSs": 0.614,
    "CS" : 0.784, "CSs": 0.731,
}

# AGG 阈值：>= 0.5 → 干扰线
AGG_THRESHOLD = 0.5

# ============================================================
# ③ 隶属函数
# ============================================================
def membership_function(x, a, b):
    """Sigmoid 隶属函数，值越高越可能是干扰线"""
    return 1.0 / (1.0 + np.exp(a * (x - b)))


def compute_AGG(mf_vals, weights):
    """加权聚合（公式 3）"""
    w_sum   = sum(weights[k] for k in mf_vals)
    agg_sum = sum(mf_vals[k] * weights[k] for k in mf_vals)
    return agg_sum / w_sum


# ============================================================
# ④ 从单个 nc 文件计算 AGG
# ============================================================
def inspect_nc_variables(filepath):
    """打印 nc 文件变量列表（调试用）"""
    with nc.Dataset(filepath, "r") as ds:
        print(f"\n=== {os.path.basename(filepath)} 变量列表 ===")
        for v in ds.variables:
            var = ds.variables[v]
            print(f"  {v:20s}  shape={var.shape}  dims={var.dimensions}")


def load_mk12_vars(ds):
    """
    从 MK12 NetCDF 文件中读取所需变量。
    MK12 标准输出变量名：Ze / W / sigma (或 SW / spectral_width 等)
    以及 Doppler 谱峰参数（若包含）。
    返回 dict，键统一为论文中的符号。
    """
    # ---------- 可能的变量名映射 ----------
    # (优先顺序列表：第一个找到的为准)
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
                # 统一处理 masked array
                if hasattr(data, "filled"):
                    data = data.filled(np.nan)
                result[key] = data.astype(np.float32)
                break

    return result


def compute_spatial_continuity(vr_2d, window_space=5):
    """
    空间连续性 CS（论文 Table 1）：
    在 5 个相邻高度格内，计算连续有效格点数，归一化到 [0,1]。
    输入：vr_2d  shape = (time, height)
    输出：cs     shape = (time, height)
    """
    valid = (~np.isnan(vr_2d)).astype(np.float32)   # 1=有效, 0=无效
    # 沿 height 轴滑动求和，再除以窗口大小
    cs = np.zeros_like(vr_2d)
    half = window_space // 2
    for h in range(vr_2d.shape[1]):
        lo = max(0, h - half)
        hi = min(vr_2d.shape[1], h + half + 1)
        cs[:, h] = valid[:, lo:hi].sum(axis=1) / window_space
    return cs


def smooth_time(arr_2d, window_time=11):
    """沿时间轴均匀平滑（窗口 = 11 个 1-min 样本）"""
    # uniform_filter1d 对 NaN 不友好，先用 nan 的补零版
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
    若 nc 中包含 Doppler 谱 (spectrum) 数据，计算 PL/PW/PS。
    若无谱数据，则用 Vr 和 SW 的代理量（近似）。
    """
    # 若已有 PL/PW/PS，直接返回
    if all(k in ds_vars for k in ("PL","PW","PS")):
        return ds_vars

    # 代理计算（近似）
    # PL ≈ Vr（左边界近似为多普勒速度）
    # PW ≈ SW（峰宽近似为谱宽）
    # PS ≈ 无法精确计算，用 Ze/PW 的比值近似
    if "Vr" in ds_vars:
        ds_vars["PL"] = np.abs(ds_vars["Vr"])        # 近似左边界
    if "SW" in ds_vars:
        ds_vars["PW"] = ds_vars["SW"]                 # 近似峰宽
    if "Ze" in ds_vars and "SW" in ds_vars:
        with np.errstate(divide="ignore", invalid="ignore"):
            # PS：Ze动态范围 / PW，作为斜度代理
            ze_lin = 10 ** (ds_vars["Ze"] / 10.0)
            ds_vars["PS"] = np.where(ds_vars["SW"] > 0,
                                      ze_lin / (ds_vars["SW"] + 1e-6),
                                      np.nan)
            # 裁剪到合理范围
            ds_vars["PS"] = np.clip(ds_vars["PS"], 0, 50)
    return ds_vars


def process_file(filepath, verbose=False):
    """
    读取单个 nc 文件，返回：
      n_interference  : 干扰线样本数 (int)
      n_precipitation : 降水样本数   (int)
      n_total_valid   : 总有效样本数  (int)
    """
    try:
        with nc.Dataset(filepath, "r") as ds:
            dvars = load_mk12_vars(ds)

        if not dvars:
            return 0, 0, 0

        # ---- 情况 A：文件已包含 AGG（算法已处理过） ----
        if "AGG" in dvars:
            agg = dvars["AGG"]
            valid_mask = ~np.isnan(agg)
            n_int  = int(np.sum(valid_mask & (agg >= AGG_THRESHOLD)))
            n_pre  = int(np.sum(valid_mask & (agg <  AGG_THRESHOLD)))
            return n_int, n_pre, n_int + n_pre

        # ---- 情况 B：从 MK12 输出变量重新计算 AGG ----
        if "Ze" not in dvars or "Vr" not in dvars:
            if verbose:
                print(f"  [跳过] {filepath}：缺少 Ze 或 Vr")
            return 0, 0, 0

        dvars = compute_peak_vars_from_spectrum(dvars)

        Ze = dvars["Ze"]    # (time, height)
        Vr = dvars["Vr"]

        # 有效数据掩码（Ze 不为 nan 且 Vr 不为 nan）
        valid_mask = (~np.isnan(Ze)) & (~np.isnan(Vr))

        # ---- 计算空间 / 时间连续性 ----
        cs  = compute_spatial_continuity(Vr, window_space=5)
        css = smooth_time(cs,  window_time=11)

        # ---- 各变量平滑 ----
        ps  = dvars.get("PS",  np.full_like(Ze, np.nan))
        pss = smooth_time(ps, window_time=11)

        # ---- 计算各隶属函数值 ----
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

        # 移除全 nan 的变量，避免影响加权
        available_keys = [k for k in mf_vals
                          if not np.all(np.isnan(mf_vals[k]))]

        if not available_keys:
            return 0, 0, 0

        # ---- 加权聚合 ----
        w_sum   = sum(WEIGHTS[k] for k in available_keys)
        agg = np.zeros_like(Ze)
        for k in available_keys:
            val = mf_vals[k]
            val = np.where(np.isnan(val), 0.0, val)
            agg += val * WEIGHTS[k]
        agg /= w_sum

        # ---- 统计 ----
        n_int = int(np.sum(valid_mask & (agg >= AGG_THRESHOLD)))
        n_pre = int(np.sum(valid_mask & (agg <  AGG_THRESHOLD)))
        return n_int, n_pre, n_int + n_pre

    except Exception as e:
        if verbose:
            print(f"  [错误] {filepath}: {e}")
        return 0, 0, 0


# ============================================================
# ⑤ 主程序：遍历所有站点 / 年份 / 文件
# ============================================================
def main():
    print("=" * 65)
    print("  MRR-2 干扰线 vs 降水样本统计")
    print("  基于 Kim & Lee (2024), Remote Sensing, 16, 3965")
    print("=" * 65)

    # ---- 首先检查第一个文件的变量结构 ----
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
        print(f"\n[诊断] 检查第一个文件的变量：{first_file}")
        inspect_nc_variables(first_file)
    else:
        print(f"\n[警告] 在 {BASE_DIR} 下未找到任何 .nc 文件，请检查路径！")
        return

    print("\n" + "-" * 65)
    print(f"{'站点':<6} {'年份':<6} {'文件数':>6} {'干扰线':>12} {'降水':>12} {'总有效':>12} {'干扰线%':>9}")
    print("-" * 65)

    # ---- 汇总统计 ----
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
        print(f"{'':6} {'小计':<6} {'':>6} {s_int:>12,} {s_pre:>12,} {s_tot:>12,} {pct:>8.2f}%")
        print("-" * 65)

    # ---- 全局汇总 ----
    pct = (grand_int / grand_tot * 100) if grand_tot > 0 else 0.0
    print(f"\n{'全局合计':<12} {grand_int:>12,} {grand_pre:>12,} {grand_tot:>12,} {pct:>8.2f}%")

    # ---- 按站点汇总 ----
    print("\n--- 按站点汇总 ---")
    print(f"{'站点':<8} {'干扰线':>12} {'降水':>12} {'总计':>12} {'干扰线%':>9}")
    for s in SITES:
        si, sp, st = site_totals[s]
        p = (si/st*100) if st > 0 else 0.0
        print(f"{s:<8} {si:>12,} {sp:>12,} {st:>12,} {p:>8.2f}%")

    # ---- 按年份汇总 ----
    print("\n--- 按年份汇总 ---")
    print(f"{'年份':<8} {'干扰线':>12} {'降水':>12} {'总计':>12} {'干扰线%':>9}")
    for y in YEARS:
        yi, yp, yt = year_totals.get(y, (0,0,0))
        p = (yi/yt*100) if yt > 0 else 0.0
        print(f"{y:<8} {yi:>12,} {yp:>12,} {yt:>12,} {p:>8.2f}%")

    # ---- 保存结果到 CSV ----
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
            w.writerow(["站点","年份","文件数","干扰线样本","降水样本","总有效样本","干扰线占比(%)"])
            w.writerows(rows)
            w.writerow([])
            w.writerow(["全局合计","",
                        sum(r[2] for r in rows),
                        sum(r[3] for r in rows),
                        sum(r[4] for r in rows),
                        sum(r[5] for r in rows),
                        round(sum(r[3] for r in rows)/sum(r[5] for r in rows)*100,2)
                        if sum(r[5] for r in rows) > 0 else 0])
        print(f"\n[完成] 结果已保存到：{csv_path}")
    except Exception as e:
        print(f"\n[警告] CSV 保存失败：{e}")


if __name__ == "__main__":
    main()
