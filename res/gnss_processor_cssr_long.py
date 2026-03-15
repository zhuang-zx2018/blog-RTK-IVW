import numpy as np
import pandas as pd
import cssrlib.gnss as gn
import cssrlib.rinex as rn
from tqdm import tqdm
from cssrlib.ephemeris import satposs
from cssrlib.gnss import sat2id, sat2prn, geodist, satazel, uTYP
from tqdm import tqdm
from cssrlib.ephemeris import satposs
from cssrlib.gnss import sat2id, sat2prn, geodist, satazel
from cssrlib.gnss import time2str
from cssrlib.gnss import uTYP,  rSigRnx
import re


def get_obs_types(o_file_path):
    """
    解析 RINEX O 文件的 SYS / # / OBS TYPES 字段
    :param o_file_path: o 文件路径
    :return: 字典，例如 {'C': ['1I', '7I', '6I']}
    """
    systems = {}

    with open(o_file_path, 'r', encoding='utf-8', errors='ignore') as f:
        lines = f.readlines()

        i = 0
        while i < len(lines):
            line = lines[i]

            # 检查是否是目标行
            if "SYS / # / OBS TYPES" in line:
                # 提取系统代码 (例如 'C') 和 观测值数量
                # RINEX 3 格式：第1列是系统标识，第4-6列是数量
                sys_code = line[0].strip()
                if not sys_code:  # 如果第一列为空，说明是延续上一行的类型
                    i += 1
                    continue

                try:
                    num_obs = int(line[3:6].strip())
                except ValueError:
                    num_obs = 0

                # 提取当前行的观测类型 (从第7列开始，每4位一个类型)
                # 格式通常是 " C1I L1I D1I..."
                obs_str = line[6:60].rstrip()
                all_obs_types = obs_str.split()

                # 如果数量还没凑够，继续读取后续行（RINEX标准允许跨行）
                while len(all_obs_types) < num_obs:
                    i += 1
                    next_line = lines[i]
                    if "SYS / # / OBS TYPES" in next_line:
                        all_obs_types.extend(next_line[6:60].split())
                    else:
                        break

                # 提取简码：通常你需要的 '1I', '7I' 是 3 位代码（如 C1I, L1I）的后两位
                # 我们这里使用 set 或者直接截取后两位并去重
                short_codes = []
                for t in all_obs_types:
                    code = t[1:]  # 截取后两位，例如 C1I -> 1I
                    if code not in short_codes:
                        short_codes.append(code)

                systems[sys_code] = short_codes

            # 到达文件头结束标志则停止，提高效率
            if "END OF HEADER" in line:
                break
            i += 1

    return systems


# 使用示例
# result = get_obs_types("your_file.26o")
# print(result)
def build_signal_list(sys_char, freq_list):
    """自动生成类似 GC1C, GL1C, GS1C, GD1C 这种形式的信号描述"""

    obs_types = ["C", "L", "S", "D"]  # 伪距/载波相位/CN0/多普勒
    sigs = []

    for freq in freq_list:            # 例如 ["1C","2W","5Q"]
        for typ in obs_types:         # C/L/S/D
            sigs.append(rSigRnx(f"{sys_char}{typ}{freq}"))

    return sigs


def process_rinex_to_df_cssr(obsfile, navfile, rr_ecef=None,pbar_pos = 1,verbose = None,pbar = None ):
    """
    全自动解析优化版：
    1. 修复了数据收集到 enph_list 但未汇总到 all_data_list 的问题
    2. 确保文件句柄正确关闭
    3. 优化了信号频段的提取逻辑
    """
    # 1. 自动获取存在的系统和频段 (使用之前定义的 get_obs_types)
    auto_systems = get_obs_types(obsfile)
    if not auto_systems:
        if verbose: print("   ! Error: No systems detected in O-file header.")
        return pd.DataFrame()

    if verbose: print(f"   -> Detected Systems: {auto_systems}")

    # 2. 读取导航文件 (只需读一次)
    nav = gn.Nav()
    dec_nav = rn.rnxdec()
    dec_nav.decode_nav(navfile, nav)

    all_data_list = []

    # 3. 遍历系统处理
    for sys_char, freq_list in auto_systems.items():
        if verbose: print(f"\n====== 处理系统 {sys_char} ({len(freq_list)} 频) ======")

        # 构建当前系统的信号列表 (C1I, L1I, S1I, D1I 等)
        sigs_sys = build_signal_list(sys_char, freq_list)

        # 重新初始化解码器以针对当前系统
        dec = rn.rnxdec()
        if dec.decode_obsh(obsfile) < 0:
            continue
        # 自动获取位置（如果未提供）
        if rr_ecef is None:
            rr_ = np.array(dec.pos)
        else:
            rr_ = np.array(rr_ecef)

        dec.setSignals(sigs_sys)
        # 关键：根据 setSignals 重新定位观测值索引
        dec.autoSubstituteSignals()
        # enph_list = []
        # gnss_list = []
        _, nep = dec.get_obs_timestamps(obsfile)

        for ne in tqdm(range(nep), desc=f"Epochs {sys_char}",leave=False):
        # for ne in range(nep):
            obs = dec.decode_obs()
            if obs is None:
                continue
            # if pbar is not None and ne % 10 == 0:
            #     pbar.set_postfix_str(f"{sys_char} ep {ne}/{nep}")
            # week,tow = gn.time2gpst(obs.t)
            utc_time= gn.gpst2utc(obs.t)  # 根据头文件信息, 原始时间为GPST时间
            tow_utc = ((utc_time.time+345600) % 604800) + utc_time.sec
            # unix_millis = int((utc_time.time + utc_time.sec) * 1000)  # 精确到毫秒
            # 卫星位置计算
            rs, vs, dts, svh, nsat = satposs(obs, nav)
            # 过滤非当前系统的卫星 (防止跨系统干扰)
            # cssrlib decode_obs 会返回当前历元所有卫星，我们要手动过滤
            valid_idx = np.where(svh == 0)[0]
            if len(valid_idx) == 0:
                if verbose :print(f'{time2str(obs.t)}时刻该星座系统无可见健康卫星')
                continue
            healthySat_rs = rs[valid_idx, :]
            healthySat_vs = vs[valid_idx, :]
            healthySat_dts = dts[valid_idx]
            healthySat_id = obs.sat[valid_idx]
            healthyRawP = obs.P[valid_idx]
            healthyRawL = obs.L[valid_idx]
            healthyRawD = obs.D[valid_idx]
            healthyRawS = obs.S[valid_idx]


            # 只处理当前系统且健康的卫星
            for i, sat in enumerate(healthySat_id):
                sys, _ = sat2prn(sat)
                rnx_sigs = dec.getSignals(sys, uTYP.L)

                # 获取高度角和方位角
                dist, los = geodist(rs[i,:], rr_)
                pos_rec = gn.ecef2pos(rr_)
                ele, azi = satazel(pos_rec, los)  # azi 需要在 local 坐标系
                ele = np.rad2deg(ele)
                azi = np.rad2deg(azi)

                # 如果你需要确保方位角在 0-360 度之间（防止出现负数）
                azi = azi % 360


                for j, sig in enumerate(rnx_sigs):      # 遍历系统内不同频段
                    # 检查索引 j 是否越界以及数据是否有效
                    if healthyRawP[i, j] == 0 and healthyRawL[i, j] == 0 \
                            and healthyRawD[i, j] == 0 and healthyRawS[i, j] == 0:
                        continue

                    all_data_list.append([
                        tow_utc,  # 0. 时间
                        sat2id(sat)[1:],  # 1. 卫星类型/gnss_sv_id
                        sig.str(),  # 2. 观测信号类型/obs_signal_type
                        sat,  # 3. 卫星编号/Svid
                        sys.name,  # 4. 星座类型/gnss_id
                        healthyRawP[i, j],  # 5. 原始伪距/RawPseudorangeMeters
                        healthyRawL[i, j],  # 6. 原始载波相位/carrier_phase
                        healthyRawD[i, j],  # 7. 原始多普勒/raw_doppler_hz
                        healthyRawS[i, j],  # 8. 载噪比/Cn0DbHz
                        *healthySat_rs[i],  # 9.10.11. 卫星位置
                        *healthySat_vs[i],  # 12.13.14. 卫星速度
                        healthySat_dts[i],  # 15. 卫星时钟偏置（卫星钟差）
                        ele,  # 16. 高度角
                        azi  # 17. 方位角
                    ])

        dec.fobs.close()  # 显式关闭文件句柄

    # 4. 构建返回
    column_names = ['UTCtime', 'satID', 'obs_signal_type', 'Svid', 'gnss_id',
                    'pseudorange', 'carrier_phase', 'raw_doppler_hz', 'CNR',
                    'SvPositionXEcefMeters', 'SvPositionYEcefMeters', 'SvPositionZEcefMeters',
                    'SvVelocityXEcefMetersPerSecond', 'SvVelocityYEcefMetersPerSecond',
                    'SvVelocityZEcefMetersPerSecond',
                    'SvClockBiasSeconds', 'EA', 'AA']

    df = pd.DataFrame(all_data_list, columns=column_names)
    return df.sort_values(['UTCtime', 'Svid']).reset_index(drop=True)