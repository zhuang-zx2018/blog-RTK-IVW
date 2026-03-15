import numpy as np
import pandas as pd
import datetime
from pyproj import Proj
import cssrlib.gnss as gn

# --- 1. 物理常数与椭球参数 (WGS84) ---
WGS84_A = 6378137.0
# WGS84_F = 1 / 298.257223563
WGS84_F = 1 / 298.257222101
WGS84_B = WGS84_A * (1 - WGS84_F)
WGS84_E2 = (WGS84_A ** 2 - WGS84_B ** 2) / (WGS84_A ** 2)
WGS84_E12 = (WGS84_A ** 2 - WGS84_B ** 2) / (WGS84_B ** 2)

MU_BDS = 3.986004418e14
OMEGA_E_BDS = 7.2921150e-5
C = 299792458.0
LAMBDA_B1 = C / 1561.098e6


# --- 2. 坐标转换工具函数 ---

def get_tow(dt):
    """计算周内秒 (GNSS周从周日开始, Python weekday周一为0)"""
    weekday = (dt.weekday() + 1) % 7
    return weekday * 86400 + dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1e6


def blh_to_ecef(lat, lon, alt):
    """大地坐标(deg)转ECEF地心直角坐标(m)"""
    lat_r, lon_r = np.radians(lat), np.radians(lon)
    N = WGS84_A / np.sqrt(1 - WGS84_E2 * np.sin(lat_r) ** 2)
    X = (N + alt) * np.cos(lat_r) * np.cos(lon_r)
    Y = (N + alt) * np.cos(lat_r) * np.sin(lon_r)
    Z = (N * (1 - WGS84_E2) + alt) * np.sin(lat_r)
    return X, Y, Z


def ne_to_blh(N, E, lon_central):
    """高斯投影反算：NE坐标转经纬度 (针对3度带/6度带)"""
    # 移除 500km 偏置
    E_offset = E - 500000.0
    a, e2 = WGS84_A, WGS84_E2

    # 底点纬度计算
    m0 = a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256)
    m2 = a * (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024)
    m4 = a * (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024)
    m6 = a * (35 * e2 ** 3 / 3072)

    Bf = N / m0
    for _ in range(5):
        Bf = (N + m2 * np.sin(2 * Bf) - m4 * np.sin(4 * Bf) + m6 * np.sin(6 * Bf)) / m0

    t = np.tan(Bf)
    eta2 = WGS84_E12 * np.cos(Bf) ** 2
    Vf = np.sqrt(1 + eta2)
    Nf = a / np.sqrt(1 - e2 * np.sin(Bf) ** 2)

    # 经纬度增量
    lat = Bf - (t * Vf ** 2 / (2 * Nf ** 2)) * E_offset ** 2 + \
          (t * Vf ** 2 / (24 * Nf ** 4)) * (5 + 3 * t ** 2 + eta2 - 9 * t ** 2 * eta2) * E_offset ** 4
    lon = (1 / (Nf * np.cos(Bf))) * E_offset - \
          (1 / (6 * Nf ** 3 * np.cos(Bf))) * (1 + 2 * t ** 2 + eta2) * E_offset ** 3

    return np.degrees(lat), np.degrees(lon) + lon_central


# --- 3. 卫星轨道计算逻辑 ---

def solve_kepler(m, e):
    E = m
    for _ in range(15):
        delta_E = (m - (E - e * np.sin(E))) / (1 - e * np.cos(E))
        E += delta_E
        if abs(delta_E) < 1e-12: break
    return E


def calculate_sat_state(nav, tow):
    A = nav['sqrtA'] ** 2
    n = np.sqrt(MU_BDS / (A ** 3)) + nav['delta_n']
    tk = tow - nav['toe']
    if tk > 302400:
        tk -= 604800
    elif tk < -302400:
        tk += 604800
    Mk = nav['m0'] + n * tk
    Ek = solve_kepler(Mk, nav['e'])
    phi_k = np.arctan2(np.sqrt(1 - nav['e'] ** 2) * np.sin(Ek), np.cos(Ek) - nav['e']) + nav['omega']
    uk = phi_k + nav['cus'] * np.sin(2 * phi_k) + nav['cuc'] * np.cos(2 * phi_k)
    rk = A * (1 - nav['e'] * np.cos(Ek)) + nav['crs'] * np.sin(2 * phi_k) + nav['crc'] * np.cos(2 * phi_k)
    ik = nav['i0'] + nav['idot'] * tk + nav['cis'] * np.sin(2 * phi_k) + nav['cic'] * np.cos(2 * phi_k)
    x_p, y_p = rk * np.cos(uk), rk * np.sin(uk)
    om_k = nav['omega0'] + (nav['omega_dot'] - OMEGA_E_BDS) * tk - OMEGA_E_BDS * nav['toe']
    X = x_p * np.cos(om_k) - y_p * np.cos(ik) * np.sin(om_k)
    Y = x_p * np.sin(om_k) + y_p * np.cos(ik) * np.cos(om_k)
    Z = y_p * np.sin(ik)
    return X, Y, Z


def calculate_az_el(rec_xyz, sat_xyz):
    dx = np.array(sat_xyz) - np.array(rec_xyz)
    r = np.linalg.norm(rec_xyz)
    lat, lon = np.arcsin(rec_xyz[2] / r), np.arctan2(rec_xyz[1], rec_xyz[0])
    T = np.array([[-np.sin(lon), np.cos(lon), 0],
                  [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
                  [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]])
    enu = T @ dx
    dist = np.linalg.norm(enu)
    el = np.degrees(np.arcsin(enu[2] / dist))
    az = np.degrees(np.arctan2(enu[0], enu[1])) % 360
    return az, el


# --- 4. 主解析函数接口 ---


import pandas as pd

import pandas as pd


def process_dat_to_df(dat_file):
    """解析 DAT 并返回位置 DF 和 自动推算的中央子午线"""

    # 1. 自动编码尝试 (优先解决 GBK 报错问题)
    encodings = ['utf-8-sig', 'gb18030', 'gbk', 'utf-8']
    df = None
    for enc in encodings:
        try:
            temp_df = pd.read_csv(dat_file, encoding=enc)
            if 'UTC时间' in temp_df.columns:
                df = temp_df
                break
        except:
            continue

    if df is None:
        raise ValueError(f"解析失败，请检查 {dat_file} 的编码或列名。")

    # 2. 计算时间点 (SecondsInWeek)
    df['SecondsInWeek'] = pd.to_datetime(df['UTC时间']).apply(get_tow)

    # --- 3. 去掉时间重复的点 ---
    # keep='first' 表示保留重复项中的第一个，去掉后续重复的
    initial_len = len(df)
    df = df.drop_duplicates(subset=['SecondsInWeek'], keep='first')

    deleted_count = initial_len - len(df)
    if deleted_count > 0:
        print(f"已自动剔除 {deleted_count} 个重复时间点")

    # 4. 自动推算中央子午线
    lon_central = round(df['经度'].mean() / 3) * 3

    # 5. 列重命名与提取
    cols = {
        'SecondsInWeek': 'UTCtime', '北': 'North', '东': 'East', '高程': 'Height',
        '纬度': 'Latitude', '经度': 'Longitude', '大地高': 'Alt',
        'X': 'X_ecef', 'Y': 'Y_ecef', 'Z': 'Z_ecef'
    }

    # 只提取存在的列，防止某些 DAT 文件缺少 XYZ
    existing_cols = {k: v for k, v in cols.items() if k in df.columns}

    return df[list(existing_cols.keys())].rename(columns=existing_cols), lon_central


def auto_process_static_truth(truth_path, L0):
    """
    全自动解析静态真值文件：
    1. 从 txt 读取 N, E, Z
    2. 将 NE 坐标反算为 BL (纬度, 经度)
    3. 将 BLH 转换为 ECEF (X, Y, Z)
    """
    # --- 1. 读取文件内容 ---
    truth_data = {}
    with open(truth_path, 'r') as f:
        for line in f:
            if ' ' in line:
                key, val = line.strip().split(' ')
                truth_data[key.strip()] = float(val)

    # 提取 N, E, Z
    N = truth_data.get('N')
    E = truth_data.get('E')
    Z = truth_data.get('Z')
    lat = truth_data.get('B')
    lon = truth_data.get('L')
    height = truth_data.get('H')
    X = truth_data.get('X')
    Y = truth_data.get('Y')
    Z_ecef = truth_data.get('Z_ecef')

    if N is None or E is None:
        raise ValueError(f"真值文件 {truth_path} 格式不正确，需包含 N: 和 E:")
    # --- 4. 封装成 DataFrame 返回 ---
    # 结构需要适配主程序的 .iloc[0] 调用方式
    gt_df = pd.DataFrame([{
        'gt_N': N,
        'gt_E': E,
        'gt_Z': Z,
        'gt_lat': lat,
        'gt_lon': lon,
        'gt_height':height,
        'gt_X_ecef': X,
        'gt_Y_ecef': Y,
        'gt_Z_ecef': Z_ecef
    }])

    return gt_df