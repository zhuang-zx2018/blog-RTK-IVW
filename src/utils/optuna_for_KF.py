# Author(s):    zhuan
# Date:         2025/9/30
# Time:         18:05

from res.utilis import *
# Your code starts here
from src.utils.package import os, pickle, optuna, Path, chi2, datetime, glob


def quick_check(arr):
    return arr[arr <= 1e5]


def plot_hist(dist_err, tripID):
    err_max = 100
    labelsize = 13
    plt.figure()
    for key, dis_err in dist_err.items():
        dis_err = np.where(dis_err > err_max, err_max, dis_err)
        binnum = int(np.ceil(max(dis_err)))
        plt.hist(dis_err, density=True, bins=binnum, rwidth=0.9, alpha=0.5,
                 label=f'{key}, mean error={np.nanmean(dis_err): .3}m')
    plt.grid()
    plt.legend(fontsize=labelsize)
    plt.title(f'Horizontal error distribution in {tripID}', fontsize=labelsize)
    plt.xlabel('Horizontal error (m)', fontsize=labelsize)
    plt.ylabel('Proportion', fontsize=labelsize)
    plt.show()


def plot_dist(dist_err, tripID):
    labelsize = 13
    plt.figure()
    for key, dis_err in dist_err.items():
        plt.plot(dis_err, label=f'{key}, mean error={np.nanmean(dis_err): .3}m')
    plt.grid()
    plt.legend(fontsize=labelsize)
    plt.title(f'Horizontal error in {tripID}', fontsize=labelsize)
    plt.xlabel('Step', fontsize=labelsize)
    plt.ylabel('Horizontal error (m)', fontsize=labelsize)
    # plt.savefig(f'{plt_folder}/Traj_org_ll_{tripID}.png', bbox_inches='tight')
    plt.show()


def quick_plot(_dist_err, tripID):
    plot_hist(_dist_err, tripID)
    plot_dist(_dist_err, tripID)


def quick_RMSE(_list):
    return np.sqrt(np.mean(np.array(_list) ** 2))


def quick_mean(_list):
    return np.mean(np.array(_list))


def Kalmanfilter_H6x6(_baseline, _sigma_x, _sigma_v, _sigma_a, _initial_P, _initial_V, _sigma_mahalanobis, _max_reject):
    _zs = _baseline[['XEcefMeters_spp', 'YEcefMeters_spp', 'ZEcefMeters_spp']].to_numpy()
    _us = _baseline[['VXEcefMeters_wls', 'VYEcefMeters_wls', 'VZEcefMeters_wls']].to_numpy()
    _baseline[
        ['XEcefMeters_R66_kf', 'YEcefMeters_R66_kf', 'ZEcefMeters_R66_kf', 'VXEcefMeters_R66_kf',
         'VYEcefMeters_R66_kf',
         'VZEcefMeters_R66_kf']] = self_Kalmanfilter_H6x6(_zs, _us, _baseline, _sigma_x, _sigma_v,
                                                          _sigma_a, _initial_P, _initial_V,
                                                          sigma_mahalanobis=_sigma_mahalanobis, verbose=0,
                                                          Q_static=False, max_reject=_max_reject)
    _guess_xyz_R66_kf = np.array(
        [_baseline['XEcefMeters_R66_kf'], _baseline['YEcefMeters_R66_kf'], _baseline['ZEcefMeters_R66_kf']])
    _true_llh = np.array([_baseline['latitude(deg)'], _baseline['longitude(deg)'], _baseline['height(m)']])
    _true_llh2XYZ = np.array(
        [coord.geodetic2ecef(_true_llh[:, i]) for i in range(_true_llh.shape[1])])  # max(true_llh.shape)
    _dist_err_xyz_R66_kf = dist_err_XYZ(_true_llh2XYZ.T, _guess_xyz_R66_kf)
    return np.nanmean(_dist_err_xyz_R66_kf)


def Kalmanfilter_raw(_baseline, _sigma_x, _sigma_v, _initial_P):
    _zs = _baseline[['XEcefMeters_spp', 'YEcefMeters_spp', 'ZEcefMeters_spp']].to_numpy()
    _us = _baseline[['VXEcefMeters_wls', 'VYEcefMeters_wls', 'VZEcefMeters_wls']].to_numpy()
    _baseline[['XEcefMeters_kf', 'YEcefMeters_kf', 'ZEcefMeters_kf']] = Kalmanfilter(_zs, _us, _baseline, _sigma_v,
                                                                                     _sigma_x,
                                                                                     _initial_P, outlier_velocity=37.)
    _guess_xyz_kf = np.array(
        [_baseline['XEcefMeters_kf'], _baseline['YEcefMeters_kf'], _baseline['ZEcefMeters_kf']])
    _true_llh = np.array([_baseline['latitude(deg)'], _baseline['longitude(deg)'], _baseline['height(m)']])
    _true_llh2XYZ = np.array(
        [coord.geodetic2ecef(_true_llh[:, i]) for i in range(_true_llh.shape[1])])  # max(true_llh.shape)
    _dist_err_xyz_kf = dist_err_XYZ(_true_llh2XYZ.T, _guess_xyz_kf)
    return np.nanmean(_dist_err_xyz_kf)


def Kalmanfilter_ned(_baseline, _sigma_x, _sigma_v, _sigma_a, interrupt_dt=7, scale=0.5, n_sigma=3.0, _initial_P=0,
                     _initial_V=0.,
                     _sigma_mahalanobis=0.99, _max_reject=10):
    """
        对输入的P作平移和旋转，对V仅作旋转
    Args:
        _baseline:
        _sigma_x:
        _sigma_v:
        _sigma_a:
        _initial_P:
        interrupt_dt:
        _initial_V:
        _sigma_mahalanobis:

    Returns:

    """
    _zs = _baseline[['XEcefMeters_spp', 'YEcefMeters_spp', 'ZEcefMeters_spp']].to_numpy()
    _us = _baseline[['VXEcefMeters_wls', 'VYEcefMeters_wls', 'VZEcefMeters_wls']].to_numpy()
    _true_llh = np.array([_baseline['latitude(deg)'], _baseline['longitude(deg)'], _baseline['height(m)']]).T
    true_llh2XYZ = np.array(
        [coord.geodetic2ecef(_true_llh[i, :]) for i in range(_true_llh.shape[0])])  # max(true_llh.shape)
    ref_local = coord.LocalCoord.from_ecef(true_llh2XYZ[0, :])
    # ref_local_zs = coord.LocalCoord.from_ecef(_zs[0, :])
    zs_ned, us_ned = [], []
    for i in range(len(_zs)):
        zs_ned.append(ref_local.ecef2ned(_zs[i, :]))
        us_ned.append(ref_local.ecef2nedv(_us[i, :]))
    zs_ned = np.array(zs_ned)
    us_ned = np.array(us_ned)
    _baseline[
        ['PN_ned_kf', 'PE_ned_kf', 'PD_ned_kf', 'VN_ned_kf', 'VE_ned_kf', 'VD_ned_kf']] = self_Kalmanfilter_H6x6(zs_ned,
                                                                                                                 us_ned,
                                                                                                                 _baseline,
                                                                                                                 _sigma_x,
                                                                                                                 _sigma_v,
                                                                                                                 _sigma_a,
                                                                                                                 _initial_P,
                                                                                                                 _initial_V,
                                                                                                                 n_sigma=n_sigma,
                                                                                                                 scale=scale,
                                                                                                                 interrupt_dt=interrupt_dt,
                                                                                                                 sigma_mahalanobis=chi2.ppf(
                                                                                                                     _sigma_mahalanobis,
                                                                                                                     df=6),
                                                                                                                 verbose=0,
                                                                                                                 Q_static=False,
                                                                                                                 max_reject=_max_reject)
    guess_ned_R66_kf = np.array([_baseline['PN_ned_kf'], _baseline['PE_ned_kf'], _baseline['PD_ned_kf']]).T
    truth_NED_gt = []
    for i in range(len(true_llh2XYZ)):
        truth_NED_gt.append(ref_local.ecef2ned(true_llh2XYZ[i, :]))
    truth_NED_gt = np.array(truth_NED_gt)
    dist_ned_2D_R66_kf, _ = dist_err_NED(truth_NED_gt, guess_ned_R66_kf)
    return calc_RMSE(dist_ned_2D_R66_kf)


def calc_RMSE(array):
    return np.sqrt(np.mean(array ** 2))


def objective(trial):
    filefolders = [
        '20250620-AM_1', '20250620-AM_2', '20250620-PM_1', '20250620-PM_2',
        '20250701-AM', '20250701-PM', '20250703-AM_1', '20250703-AM_2', '20250703-PM_1', '20250703-PM_2',
        '20250708-AM_1', '20250708-AM_2',
        '20250718-PM_1', '20250718-PM_2', '20250719-AM_1', '20250719-AM_2',
        '20250723-AM_1', '20250723-AM_2', '20250723-PM_1', '20250723-PM_2']
    params_R66_kf = {
        # '_sigma_x': trial.suggest_float('_sigma_x', 1e0, 1e1),
        '_sigma_x': 4.766412011,
        # '_sigma_v': trial.suggest_float('_sigma_v', 1e0, 1e1),
        '_sigma_v': 1.677028651,
        # '_sigma_a': trial.suggest_float('_sigma_a', 1e0, 1e1),
        '_sigma_a': 2.692999795,
        # 'interrupt_dt': trial.suggest_int('interrupt_dt', 3, 15, step=1),
        'interrupt_dt': 7,
        'scale': trial.suggest_float('scale', 0.05, 1),
        'n_sigma': trial.suggest_float('n_sigma', 1.0, 2e1, log=True),
        '_sigma_mahalanobis': trial.suggest_float('_sigma_mahalanobis', 0.9, 0.9999999999999999, log=True),
        "_max_reject": 10,
    }
    results = []
    triptype = None  # None指所有类型, forest指单跑forest
    pth = "/mnt/sdb/home/dingweizu/zhuangzx/HAIGE_KF_Refactoring/data/processed/Cache_baseline"
    for filefolder in tqdm(filefolders, position=1, colour='green', leave=False):
        logging.info(f'########## Processing data: {filefolder} #############')
        # 构建通配符路径 (Pattern Construction)
        # 这里的 * 会匹配 _baseline_{triptype} 后面的任意字符
        if triptype is not None:
            search_pattern = os.path.join(pth, f"{filefolder}_baseline_{triptype}*.pkl")
        else:
            search_pattern = os.path.join(pth, f"{filefolder}_baseline_*.pkl")
        # 获取所有匹配的文件列表
        matched_files = glob(search_pattern)
        # (可选) 排序，保证处理顺序一致
        matched_files.sort()
        if not matched_files:
            logging.warning(f"No files found for pattern: {search_pattern}")
            continue
        # 第二层循环（对应你的 while 逻辑）：遍历该文件夹下的所有匹配文件
        for cache_path in matched_files:
            # glob 返回的文件肯定是存在的，但为了工程稳健性保留 exists 检查
            if os.path.exists(cache_path):
                with open(cache_path, 'rb') as f:
                    baseline = pickle.load(f)

                # 运行 Kalman Filter 并保存结果
                # 使用 **params_R66_kf 将字典解包传入
                results.append(Kalmanfilter_ned(baseline, **params_R66_kf))
    mean_error = np.mean(results)
    return mean_error


# ===============替换 =================================
# params_kf = {
#     '_sigma_x': trial.suggest_float('_sigma_x', 0.1, 40.0),
#     '_sigma_v': trial.suggest_float('_sigma_v', 0.1, 40.0),
#     '_initial_P': trial.suggest_float('_initial_P', 0.1, 100.0),
# }
# results.append(Kalmanfilter_raw(baseline, **params_kf))

if __name__ == '__main__':
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    print(f"CUDA_VISIBLE_DEVICES: {os.environ['CUDA_VISIBLE_DEVICES']}")
    n_trials = 1
    read_lines_num = 20
    sampler_seed = 12
    sampler = optuna.samplers.TPESampler(
        seed=sampler_seed,
        n_startup_trials=10,
        multivariate=True,  # 可选：更强地联合采样（适合多参）
        constant_liar=True  # 关键：并行时减少重复参数
    )
    # Task = f"Optuna_KF_NED_{datetime.now().strftime('%Y%m%d')}_all"
    Task = f"Optuna_KF_NED_20260127_all"
    storage = optuna.storages.RDBStorage(
        # url=f"sqlite:////mnt/sdb/home/dingweizu/zhuangzx/HAIGE_KF_Refactoring/results/KF_optuna/Optuna_KF_NED_{datetime.now().strftime('%Y%m%d')}_all.db",
        url=f"sqlite://///mnt/sdb/home/dingweizu/zhuangzx/HAIGE_KF_Refactoring/results/KF_optuna/Optuna_KF_NED_20260127_all.db",
        engine_kwargs={"connect_args": {"timeout": 60.0}}  # 写锁等待
    )
    study = optuna.create_study(
        study_name=f'Optuna_KF_NED_{datetime.now().strftime("%Y%m%d")}_2',
        direction='minimize',
        sampler=sampler,
        storage=storage,
        load_if_exists=True,
    )
    excel_rows = []
    with tqdm(total=n_trials, position=0, colour='red') as pbar:
        def tqdm_callback(_study, _trial):
            pbar.update(1)


        study.optimize(
            objective,
            n_trials=n_trials,
            gc_after_trial=True,
            show_progress_bar=True,
            n_jobs=8,
            callbacks=[tqdm_callback]
        )
    result_pth = "/mnt/sdb/home/dingweizu/zhuangzx/HAIGE_KF_Refactoring/results/KF_optuna"
    # Task = "KF"

    df = study.trials_dataframe(attrs=("number", "state", "value", "params", "duration"))
    # ==== 直接从 Optuna 数据库拉取并保存 Top-N ====
    try:
        # 过滤完成的 trial
        df_complete = df[df["state"] == "COMPLETE"].copy()

        # 按目标方向选前N名

        if str(study.direction.name).upper() == "MAXIMIZE":
            top = df_complete.nlargest(read_lines_num, "value")
        elif str(study.direction.name).upper() == "MINIMIZE":
            top = df_complete.nsmallest(read_lines_num, "value")
        else:
            raise ValueError("未知优化方向")

        # 另存成一个 Top-N 文件；避免与全量结果冲突
        Path(result_pth).mkdir(parents=True, exist_ok=True)
        top_path = f"{result_pth}/{Task}.csv"
        top.to_csv(top_path, index=False)

        # 基本验证
        assert Path(top_path).exists(), f"Top-N 写入失败：{top_path} 不存在"
        # 可选：再读一次并校验行数
        # check_top = pd.read_excel(top_path, engine="openpyxl")
        # assert len(check_top) <= read_lines_num, "Top-N 文件行数异常"

        logging.info(f"Top-N 最优结果已保存：{top_path}")
    except Exception as e:
        logging.error(f"保存 Top-N 失败：{e}")
    print("Best parameters:", study.best_params)
