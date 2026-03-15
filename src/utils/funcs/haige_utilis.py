# import library
import src.utils.gnss_lib.coordinates as coord
from src.utils.package import np, radians, sin, cos, asin, sqrt, haversine, pd, logging


def exp_average(data, expFactor=0.1):
    expRawRewards = np.zeros(data.shape)
    for i in range(data.shape[0]):
        expRaw = 0.0
        J = 0.0
        for j in range(data.shape[1]):
            J *= (1.0 - expFactor)
            J += expFactor
            rate = expFactor / J
            expRaw = (1 - rate) * expRaw
            expRaw += rate * data[i][j]
            expRawRewards[i, j] = expRaw
    return expRawRewards


def exp_average_list(data, expFactor=0.1):
    expRawRewards = np.zeros(len(data))
    expRaw = 0.0
    J = 0.0
    for j in range(len(data)):
        J *= (1.0 - expFactor)
        J += expFactor
        rate = expFactor / J
        expRaw = (1 - rate) * expRaw
        expRaw += rate * data[j]
        expRawRewards[j] = expRaw
    return expRawRewards


def extract_between(string, start_char, end_char):
    start_index = string.find(start_char)
    end_index = string.find(end_char, start_index)

    if start_index != -1 and end_index != -1:
        # 提取 start_char 和 end_char 之间的字符串
        return string[start_index + 1:end_index]
    else:
        return None  # 如果没有找到字符，返回 None


def geodistance(lng1, lat1, lng2, lat2):
    lng1, lat1, lng2, lat2 = map(radians, [float(lng1), float(lat1), float(lng2), float(lat2)])  # 经纬度转换成弧度
    dlon = lng2 - lng1
    dlat = lat2 - lat1
    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    distance = 2 * asin(sqrt(a)) * 6371 * 1000  # 地球平均半径，6371km
    distance = round(distance / 1000, 3)
    return distance


def cal_distance(row):
    """
    计算两个经纬度点之间的距离
    """
    long1 = row['LongitudeDegrees_truth']
    lat1 = row['LatitudeDegrees_truth']
    long2 = row['lngDeg_RLpredict']
    lat2 = row['latDeg_RLpredict']
    long3 = row['LongitudeDegrees']
    lat3 = row['LatitudeDegrees']
    g1 = (lat1, long1)
    g2 = (lat2, long2)
    g3 = (lat3, long3)
    # g1 = (long1, lat1)
    # g2 = (long2, lat2)
    # g3 = (long3, lat3)
    ret1 = haversine(g1, g2, unit='m')
    ret2 = haversine(g1, g3, unit='m')
    result1 = "%.7f" % ret1
    result2 = "%.7f" % ret2
    return result1, result2


def cal_distance_ecef(row, baseline_mod):
    """
    计算两个经纬度点之间的距离
    """
    y1 = row['ecefY_gt']
    x1 = row['ecefX_gt']
    z1 = row['ecefZ_gt']
    y2 = row['Y_RLpredict']
    x2 = row['X_RLpredict']
    z2 = row['Z_RLpredict']
    x3, y3, z3 = None, None, None
    if 'spp' in baseline_mod:
        y3 = row['YEcefMeters_spp']
        x3 = row['XEcefMeters_spp']
        z3 = row['ZEcefMeters_spp']
    elif baseline_mod == 'rtk':
        y3 = row['YEcefMeters_rtk']
        x3 = row['XEcefMeters_rtk']
        z3 = row['ZEcefMeters_rtk']
    # ret1 = haversine(g1, g2, unit='m')
    # ret2 = haversine(g1, g3, unit='m')
    llh1 = coord.ecef2geodetic_robust([x1, y1, z1])
    llh3 = coord.ecef2geodetic_robust([x3, y3, z3])
    llerr2 = haversine((llh1[0], llh1[1]), (llh3[0], llh3[1]), unit='m')
    # llerr2 = pmv.vdist(llh1[0],llh1[1], llh3[0],llh3[1])
    herr2 = (llh3[-1] - llh1[-1])
    herrabs2 = np.abs(llh3[-1] - llh1[-1])
    result1 = np.sqrt(((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2))
    result2 = np.sqrt(((x3 - x1) ** 2 + (y3 - y1) ** 2 + (z3 - z1) ** 2))
    if np.isnan(x2) or np.isnan(y2) or np.isnan(z2):
        xerr1 = np.nan
        yerr1 = np.nan
        zerr1 = np.nan
        llerr1 = np.nan
        herr1 = np.nan
        herrabs1 = np.nan
    else:
        xerr1 = np.sqrt(((x2 - x1) ** 2))
        yerr1 = np.sqrt(((y2 - y1) ** 2))
        zerr1 = np.sqrt(((z2 - z1) ** 2))
        llh2 = coord.ecef2geodetic_robust([x2, y2, z2])
        llerr1 = haversine((llh1[0], llh1[1]), (llh2[0], llh2[1]), unit='m')
        # llerr1 = pmv.vdist(llh1[0],llh1[1],llh2[0],llh2[1])
        herr1 = (llh2[-1] - llh1[-1])
        herrabs1 = np.abs(llh2[-1] - llh1[-1])
    xerr2 = np.sqrt(((x3 - x1) ** 2))
    yerr2 = np.sqrt(((y3 - y1) ** 2))
    zerr2 = np.sqrt(((z3 - z1) ** 2))

    return result1, result2, xerr1, yerr1, zerr1, xerr2, yerr2, zerr2, llerr1, herr1, llerr2, herr2, herrabs1, herrabs2


def calc_haversine(lat1, lon1, lat2, lon2):
    """Calculates the great circle distance between two points
    on the earth. Inputs are array-like and specified in decimal degrees.
    """
    RADIUS = 6_367_000
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + \
        np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    dist = 2 * RADIUS * np.arcsin(a ** 0.5)
    return dist


def percentile50(x):
    return np.percentile(x, 50)


def percentile95(x):
    return np.percentile(x, 95)


def get_train_score(df, gt):
    gt = gt.rename(columns={'latDeg': 'latDeg_gt', 'lngDeg': 'lngDeg_gt'})
    df = df.merge(gt, on=['collectionName', 'phoneName', 'millisSinceGpsEpoch'], how='inner')
    # calc_distance_error
    df['err'] = calc_haversine(df['latDeg_gt'], df['lngDeg_gt'], df['latDeg'], df['lngDeg'])
    # calc_evaluate_score
    df['phone'] = df['collectionName'] + '_' + df['phoneName']
    res = df.groupby('phone')['err'].agg([percentile50, percentile95])
    res['p50_p90_mean'] = (res['percentile50'] + res['percentile95']) / 2
    score = res['p50_p90_mean'].mean()
    return score


def process_test(test: pd.DataFrame, baseline_mod, result_type):
    # 创建所有距离量的列映射 (列名: 结果索引)
    distance_columns = {
        'rl_distance': 0,
        'or_distance': 1,
        'rl_xdistance': 2,
        'rl_ydistance': 3,
        'rl_zdistance': 4,
        'or_xdistance': 5,
        'or_ydistance': 6,
        'or_zdistance': 7,
        'rl_lldistance': 8,
        'rl_hdistance': 9,
        'or_lldistance': 10,
        'or_hdistance': 11,
        'rl_habsdistance': 12,
        'or_habsdistance': 13,
    }
    # 批量生成基础列
    raw_results = test.apply(lambda row: cal_distance_ecef(row, baseline_mod), axis=1)
    if isinstance(raw_results, pd.DataFrame):
        # 如果已经是 DataFrame，提取 numpy 数组 (去掉该死的列名)
        data_values = raw_results.values
    else:
        # 如果是 Series (里面是 list)，用 tolist() 展开
        data_values = raw_results.tolist()

    # 3. 重建干净的 DataFrame (列名强制为 0, 1, 2...)
    results = pd.DataFrame(data_values, index=test.index)
    for col, idx in distance_columns.items():
        if idx in results.columns:
            test[col] = results[idx]
        else:
            logging.warning(f"Warning: Index {idx} not found in calculation results.")
    if "2D" in result_type:
        test['error'] = test['rl_lldistance'] - test['or_lldistance']
    elif "3D" in result_type:
        # 生成误差列
        test['error'] = test['rl_distance'] - test['or_distance']
    else:
        print("result_type default 3D.")
        test['error'] = test['rl_distance'] - test['or_distance']
    # 批量生成count列
    column_lists = ['distance', 'xdistance', 'ydistance', 'zdistance', 'lldistance', 'hdistance',
                    'habsdistance']
    for prefix in ['rl', 'or']:
        for col in column_lists:
            full_col_name = f'{prefix}_{col}'
            # === 修复核心: 只有当列真的存在时，才进行astype操作 ===
            if full_col_name in test.columns:
                test[f'count_{full_col_name}'] = test[full_col_name].astype(float)
            # ==================================================
    return test


def gen_tmp_dic(train_tripIDnum: int, tripIDlist, test):
    # 基础键和统计量配置
    field_mapping = {
        # 格式：'原始字段后缀': '键名中间部分'
        'xdistance': 'xdistance',
        'ydistance': 'ydistance',
        'zdistance': 'zdistance',
        'lldistance': 'llerr',
        'hdistance': 'herr',
        'habsdistance': 'habserr',
    }

    stat_config = [
        ('mean', np.mean),
        ('std', np.std),
        ('min', np.nanmin),
        ('max', np.nanmax),
    ]

    tmp_dic = {'tripID': tripIDlist[train_tripIDnum]}

    # 批量生成统计字段
    for prefix in ['rl', 'or']:
        for data_field, key_field in field_mapping.items():
            col_name = f"{prefix}_{data_field}"
            for stat_name, stat_func in stat_config:
                tmp_dic[f"{prefix}_{key_field}_{stat_name}"] = stat_func(test[col_name])
    return tmp_dic


def gen_test(pd_train: pd.DataFrame, baseline_mod: str):
    if 'spp' in baseline_mod:
        test = pd_train.loc[:, [
                                   'ecefX_gt', 'ecefY_gt', 'ecefZ_gt', 'X_RLpredict', 'Y_RLpredict', 'Z_RLpredict',
                                   'XEcefMeters_spp', 'YEcefMeters_spp', 'ZEcefMeters_spp',
                                   'XEcefMeters_kf', 'YEcefMeters_kf', 'ZEcefMeters_kf'
                               ]]
    elif baseline_mod == 'rtk':
        test = pd_train.loc[:, [
                                   'ecefX_gt', 'ecefY_gt', 'ecefZ_gt', 'X_RLpredict', 'Y_RLpredict', 'Z_RLpredict',
                                   'XEcefMeters_rtk', 'YEcefMeters_rtk', 'ZEcefMeters_rtk'
                               ]]
    else:
        raise ValueError(f'test baseline_mod {baseline_mod} is not supported.')
    assert test is not None, f"test完成创建"
    return test


def traj_record(pd_train, baseline_mod, logdirname, tripIDlist, train_tripIDnum, extend_col):
    if baseline_mod == 'spp':
        if 'XEcefMeters_ublox' in pd_train.columns:
            record_columns = ['UTCtime', 'ecefX_gt', 'ecefY_gt', 'ecefZ_gt', 'X_RLpredict', 'Y_RLpredict',
                              'Z_RLpredict', 'XEcefMeters_kf', 'YEcefMeters_kf', 'ZEcefMeters_kf',
                              'XEcefMeters_spp', 'YEcefMeters_spp', 'ZEcefMeters_spp',
                              'XEcefMeters_ublox', 'YEcefMeters_ublox', 'ZEcefMeters_ublox',
                              'llerr_spp', 'llerr_rl', 'llerr_kf',
                              'CN0_mean', 'EA_mean', 'PR_mean', 'satnum', 'velocity',
                              'VX_RLpredict', 'VY_RLpredict', 'VZ_RLpredict',
                              'VXEcefMeters_wls', 'VYEcefMeters_wls', 'VZEcefMeters_wls',
                              'X_KFpredict', 'Y_KFpredict', 'Z_KFpredict',
                              'VX_KFpredict', 'VY_KFpredict', 'VZ_KFpredict',
                              ]  # UnixTimeMillis ,'HPL','2derr','HPL_gt','2derr_spp'
        else:
            # 可选列：'CN0_mean','EA_mean','PR_mean','satnum','velocity'
            record_columns = ['UTCtime', 'ecefX_gt', 'ecefY_gt', 'ecefZ_gt', 'X_RLpredict', 'Y_RLpredict',
                              'Z_RLpredict', 'XEcefMeters_kf', 'YEcefMeters_kf', 'ZEcefMeters_kf',
                              'XEcefMeters_spp', 'YEcefMeters_spp', 'ZEcefMeters_spp',
                              'HPL', 'llerr_spp', 'llerr_rl', 'llerr_kf',
                              'CN0_mean', 'EA_mean', 'PR_mean', 'satnum', 'velocity',
                              'VX_RLpredict', 'VY_RLpredict', 'VZ_RLpredict',
                              'VXEcefMeters_wls', 'VYEcefMeters_wls', 'VZEcefMeters_wls',
                              'X_KFpredict', 'Y_KFpredict', 'Z_KFpredict',
                              'VX_KFpredict', 'VY_KFpredict', 'VZ_KFpredict',
                              ]  # UnixTimeMillis ,
            # record_columns = ['UTCtime', 'ecefX_gt', 'ecefY_gt', 'ecefZ_gt', 'X_RLpredict', 'Y_RLpredict',
            #                   'Z_RLpredict', 'XEcefMeters_kf', 'YEcefMeters_kf', 'ZEcefMeters_kf',
            #                   'XEcefMeters_spp', 'YEcefMeters_spp', 'ZEcefMeters_spp', 'llerr_spp',
            #                   'llerr_rl']  # UnixTimeMillis ,

    elif baseline_mod == 'rtk':
        record_columns = [
            'UTCtime', 'gt_X_ecef', 'gt_Y_ecef', 'gt_Z_ecef',
        ]  # UnixTimeMillis
        record_columns.extend(extend_col)
    else:
        raise ValueError(f'test baseline_mod {baseline_mod} is not supported.')
    try:
        pd_record = pd_train[record_columns]
    except Exception as e:
        logging.error(f"{e}")
        pd_record = pd_train[
            ['UTCtime', 'ecefX_gt', 'ecefY_gt', 'ecefZ_gt', 'X_RLpredict', 'Y_RLpredict', 'Z_RLpredict',
             'XEcefMeters_kf', 'YEcefMeters_kf', 'ZEcefMeters_kf',
             'XEcefMeters_spp', 'YEcefMeters_spp', 'ZEcefMeters_spp']]
    # pd_record = pd_record[pd_record['X_RLpredict'].notnull()]
    pd_record.to_csv(logdirname / f'rl_traj_{tripIDlist[train_tripIDnum].replace("/", "_")}.csv', index=True)
