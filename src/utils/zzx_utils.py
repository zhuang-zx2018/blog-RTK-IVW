# Author(s):    zhuan
# Date:         2025/9/20
# Time:         19:43


# Your code starts here
import logging.config

from src.utils.funcs.haige_utilis import gen_tmp_dic, process_test
from src.utils.package import wraps, time, logging, th, DictConfig, math, ColoredFormatter, os, random, np, initialize, \
    OmegaConf, compose, pd, List, Optional


def setup_logging(level=logging.INFO):
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # 2: WARNING, 3: ERROR
    # try:
    #     from absl import logging as absl_logging
    #     absl_logging.set_verbosity(absl_logging.ERROR)
    # except Exception as e:
    #     logging.warning(f"main: absl.logging.set_verbosity failed: {e}")

    logging.captureWarnings(True)
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)

    h = logging.StreamHandler()  # 输出到 stderr
    fmt = ColoredFormatter(
        "%(log_color)s[%(asctime)s][%(name)s][%(levelname)s]%(reset)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        log_colors={
            "DEBUG": "cyan",
            "INFO": "green",
            "WARNING": "yellow",
            "ERROR": "red",
            "CRITICAL": "bold_red",
        },
        # 可选：对 message 二次着色
        secondary_log_colors={
            "message": {
                "WARNING": "yellow",
                "ERROR": "red",
                "CRITICAL": "bold_red",
            }
        },
        style="%"  # 使用 %-style 格式
    )
    h.setFormatter(fmt)
    root.addHandler(h)

    # 业务 logger 只冒泡
    my_logger = logging.getLogger("my_logger")
    my_logger.handlers.clear()
    my_logger.propagate = True


def timing_minutes(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
        duration = end - start
        minutes = int(duration // 60)
        seconds = duration % 60
        logging.info(f"[⏱] 函数 '{func.__name__}' 执行时间: {minutes} 分 {seconds: .2f} 秒")
        return result

    return wrapper


def self_schedule(cfg, cfg_schedule: DictConfig):
    """
    返回 float（无调度）或 callable(progress_remaining)->float 的 schedule。
    progress_remaining: 1 -> 0
    """
    mode = cfg_schedule.mode
    start = cfg_schedule.start
    end = cfg_schedule.end
    piecewise = cfg_schedule.piecewise
    mode = (mode or "none").lower()
    if mode in ("none", "None", "", None):
        # 直接返回起始值（常数）
        return None
    elif mode == "static":
        assert start is not None, "静态模式需提供 start"
        return start

    elif mode == "linear":
        assert end is not None, "linear 模式需提供 end"

        def fn(progress: float) -> float:
            if hasattr(cfg_schedule, 'warmup_ratio'):
                if (1 - progress) < cfg_schedule.warmup_ratio:
                    return start
            return end + (start - end) * float(progress)

        return fn

    elif mode == "cosine_decent":
        assert end is not None, "cosine 模式需提供 end"

        # 余弦退火：progress=1 -> start, progress=0 -> end
        def fn(progress: float) -> float:
            cos_decay = 0.5 * (1.0 + math.cos(math.pi * (1.0 - float(progress))))
            return end + (start - end) * cos_decay

        return fn

    elif mode == "cosine_ascend":
        assert end is not None, "cosine 模式需提供 end"

        # 余弦上升：progress=1 -> start, progress=0 -> end
        def fn(progress: float) -> float:
            cos_ascend = 0.5 * (1.0 + math.cos(math.pi * (2.0 - float(progress))))
            # cos_decay = 0.5 * (1.0 + math.cos(math.pi * (1.0 - float(progress))))
            return end + (start - end) * cos_ascend

        return fn

    elif mode == "piecewise":
        # piecewise: [[threshold, value], ...] 其中 threshold 是 progress_remaining 的阈值
        # 例如 progress>=0.8 用 value0, progress>=0.5 用 value1, ...
        steps = sorted([(float(t), None if v == "None" else float(v)) for t, v in piecewise],
                       key=lambda x: -x[0])

        def fn(progress: float) -> float:
            for thr, val in steps:
                if progress >= thr:
                    return val
            # 都不满足时，返回最后一个或end/start的回退
            if end is not None:
                return end
            return start

        return fn
    elif mode == "steplr":
        def fn(optimizer: th.optim.Optimizer, step_size: int = cfg_schedule.steplr.step_size,
               gamma=cfg_schedule.steplr.gamma) -> th.optim.lr_scheduler.StepLR:
            return th.optim.lr_scheduler.StepLR(optimizer, step_size=step_size * cfg.model.model.n_epochs,
                                                gamma=gamma)

        return fn
    # 其他自定义模式可在此扩展
    return float(start)


def seed_torch(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)  # 为了禁止hash随机化，使得实验可复现
    np.random.seed(seed)
    th.manual_seed(seed)
    th.cuda.manual_seed(seed)
    th.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    th.backends.cudnn.benchmark = False
    th.backends.cudnn.deterministic = True


def cfg_debug():
    """
    调试模式
    :return:
    """
    try:
        # config_path 相对于当前 .py 文件所在目录
        with initialize(config_path='../../conf'):
            cfg = compose(config_name='config')
        if cfg.verbose >= 2:
            logging.info(OmegaConf.to_yaml(cfg, resolve=False))  # 看合成后的树形（未解析插值）
        OmegaConf.resolve(cfg)  # 尝试解析所有 ${...}
        logging.info("Resolved Cfg OK!")  # 如果这里抛 RecursionError，就说明仍有环
        return True
    except Exception as e:
        print(f"Resolve failed: {e}")
        return False


def recording_results_ecef_rtk(test_type, data_truth_dic, eval_tripID_loop_range, tripIDlist, logdirname,
                               baseline_mod,
                               _traj_record=False, verbose=0, step=None, result_type="2D_RMSE", extend_col: List = None,
                               target_col: List = None, rtk_valid_point_test: Optional[str] = "Mode1",
                               rtk_valid_level: int = 0):
    error_mean_all = 0
    rl_distances_mean_all = 0
    or_distances_mean_all = 0
    rl_ll_mean_all = 0
    or_ll_mean_all = 0
    error_std_all = 0
    rl_distances_std_all = 0
    rl_ll_std_all = 0
    or_distances_std_all = 0
    or_ll_std_all = 0
    pd_gen = False
    error_pd, rl_distance_pd, or_distance_pd, xyz_distance_pd = None, None, None, None
    rl_distances_rmse, rl_llerr_rmse = [], []
    or_distances_rmse, or_llerr_rmse = [], []
    os.makedirs(logdirname, exist_ok=True)
    for train_tripIDnum in eval_tripID_loop_range:
        try:
            tripid = tripIDlist[train_tripIDnum]
            pd_train = data_truth_dic[tripid]
            pd_train = pd_train[pd_train['X_RLpredict'].notnull()]
            pd_train = pd_train[pd_train['solution_stat'].notnull()]
            if rtk_valid_point_test == "Mode1":
                pd_train = pd_train[pd_train['solution_stat'] <= rtk_valid_level]
                if len(pd_train) == 0:
                    logging.info(f"{tripid=} {rtk_valid_point_test=} is empty!")
                    continue
            elif rtk_valid_point_test == "Mode2":
                pd_train = pd_train[pd_train['solution_stat'] > rtk_valid_level]
                if len(pd_train) == 0:
                    logging.info(f"{tripid=} {rtk_valid_point_test=} is empty!")
                    continue
            else:
                pass
            if _traj_record:
                traj_record(pd_train=pd_train, baseline_mod=baseline_mod, logdirname=logdirname, tripIDlist=tripIDlist,
                            train_tripIDnum=train_tripIDnum, extend_col=extend_col)
            test = gen_test(pd_train=pd_train, baseline_mod=baseline_mod, target_col=target_col)
            test = process_test(test=test, baseline_mod=baseline_mod, result_type=result_type)
            rl_distances_rmse.append(test['rl_distance'].values)
            or_distances_rmse.append(test['or_distance'].values)
            rl_llerr_rmse.append(test['rl_lldistance'].values)
            or_llerr_rmse.append(test['or_lldistance'].values)

            rl_lldistance = test['rl_lldistance']
            or_lldistance = test['or_lldistance']
            if verbose >= 2:
                logging.info(
                    f'RL LL distance: {np.mean(rl_lldistance): 4.3f} + {np.std(rl_lldistance): 4.3f}, OR LL distances: {np.mean(or_lldistance): 4.3f} + {np.std(or_lldistance): 4.3f}.')
            tmp_dic = gen_tmp_dic(train_tripIDnum=train_tripIDnum, tripIDlist=tripIDlist, test=test)
            error_pd, rl_distance_pd, or_distance_pd, xyz_distance_pd, pd_gen = gen_pd(test, tmp_dic, train_tripIDnum,
                                                                                       tripIDlist, result_type, pd_gen,
                                                                                       error_pd, rl_distance_pd,
                                                                                       or_distance_pd,
                                                                                       xyz_distance_pd)
            std_dic = {
                'error_std': test['error'].describe()['std'],
                'rl_distance_std': test['count_rl_distance'].describe()['std'],
                'or_distance_std': test['count_or_distance'].describe()['std'],
                'rl_ll_std': test['rl_lldistance'].describe()['std'],
                'or_ll_std': test['or_lldistance'].describe()['std'],
            }
            if len(test) == 1:  # 排除test只有一行无法计算std的极端情况
                for key, value in std_dic.items():
                    std_dic[key] = 0
            error_mean_all += test['error'].describe()['count'] * test['error'].describe()['mean']
            rl_distances_mean_all += test['count_rl_distance'].describe()['count'] * \
                                     test['count_rl_distance'].describe()['mean']
            rl_ll_mean_all += test['rl_lldistance'].describe()['count'] * test['rl_lldistance'].describe()['mean']
            or_ll_mean_all += test['or_lldistance'].describe()['count'] * test['or_lldistance'].describe()['mean']
            or_distances_mean_all += test['count_or_distance'].describe()['count'] * \
                                     test['count_or_distance'].describe()['mean']

            error_std_all += test['error'].describe()['count'] * std_dic['error_std']
            rl_distances_std_all += test['count_rl_distance'].describe()['count'] * \
                                    std_dic['rl_distance_std']
            rl_ll_std_all += test['rl_lldistance'].describe()['count'] * std_dic['rl_ll_std']
            or_distances_std_all += test['count_or_distance'].describe()['count'] * \
                                    std_dic['or_distance_std']
            or_ll_std_all += test['or_lldistance'].describe()['count'] * std_dic['or_ll_std']
        except Exception as e:
            import traceback
            print(f'Episode {train_tripIDnum} error: {e}')
            traceback.print_exc()
    if error_pd is None:
        logging.info(f"{test_type} is empty in {rtk_valid_point_test=}")
        result_dict = {
            'rl_3D_err': 1e-8,
            'or_3D_err': 1e-8,
            'rl_ll_err': 1e-8,
            'or_ll_err': 1e-8,
            'rl_3D_err_RMSE': 1e-8,
            'or_3D_err_RMSE': 1e-8,
            'rl_ll_err_RMSE': 1e-8,
            'or_ll_err_RMSE': 1e-8,
        }
        return result_dict
    num_total_err = np.sum(error_pd.loc['count', :])
    # num_total_rl = np.sum(rl_distance_pd.loc['count', :])
    num_total_or = np.sum(or_distance_pd.loc['count', :])
    error_min = np.min(error_pd.loc['min', :])
    error_max = np.max(error_pd.loc['max', :])
    if "2D" in result_type:
        error_pd, rl_distance_pd, or_distance_pd = add_avg_col_pd(error_pd, rl_distance_pd, or_distance_pd,
                                                                  error_mean_all, rl_ll_mean_all,
                                                                  or_ll_mean_all,
                                                                  error_std_all, rl_ll_std_all,
                                                                  or_ll_std_all)
    else:
        error_pd, rl_distance_pd, or_distance_pd = add_avg_col_pd(error_pd, rl_distance_pd, or_distance_pd,
                                                                  error_mean_all, rl_distances_mean_all,
                                                                  or_distances_mean_all,
                                                                  error_std_all, rl_distances_std_all,
                                                                  or_distances_std_all)
    record_pd(error_pd, rl_distance_pd, or_distance_pd, xyz_distance_pd, logdirname, test_type, step,
              result_type=result_type[:2], rtk_fixed_test=rtk_valid_point_test)
    avg_xyz_err, avg_xyz_or_err, avg_rl_llerr, avg_or_llerr = gen_result_err(rl_distances_mean_all,
                                                                             or_distances_mean_all, rl_ll_mean_all,
                                                                             or_ll_mean_all,
                                                                             num_total_err=num_total_or)
    # calculate rmse of methods
    rl_llerr_rmse, or_llerr_rmse, rl_distances_rmse, or_distances_rmse = gen_result_err_RMSE(rl_llerr_rmse,
                                                                                             or_llerr_rmse,
                                                                                             rl_distances_rmse,
                                                                                             or_distances_rmse)
    if verbose >= 2:
        logging.info(
            f'{test_type} Performances: count {num_total_err: 1.0f}, compared with baseline mean: {error_mean_all / num_total_err: 4.3f}+{error_std_all / num_total_err: 4.3f}m, '
            f'min: {error_min: 4.3f}m, max: {error_max: 4.3f}m.')
    result_dict = {
        'rl_3D_err': avg_xyz_err,
        'or_3D_err': avg_xyz_or_err,
        'rl_ll_err': avg_rl_llerr,
        'or_ll_err': avg_or_llerr,
        'rl_3D_err_RMSE': rl_distances_rmse,
        'or_3D_err_RMSE': or_distances_rmse,
        'rl_ll_err_RMSE': rl_llerr_rmse,
        'or_ll_err_RMSE': or_llerr_rmse,
    }
    return result_dict


def gen_result_err(*args, num_total_err=-1):
    results = []
    for i in args:
        results.append(i / num_total_err)
    return results


def gen_test(pd_train: pd.DataFrame, baseline_mod: str, target_col: List):
    if 'spp' in baseline_mod:
        test = pd_train.loc[:, [
                                   'ecefX_gt', 'ecefY_gt', 'ecefZ_gt', 'X_RLpredict', 'Y_RLpredict', 'Z_RLpredict',
                                   'XEcefMeters_spp', 'YEcefMeters_spp', 'ZEcefMeters_spp',
                                   'XEcefMeters_kf', 'YEcefMeters_kf', 'ZEcefMeters_kf'
                               ]]
    elif baseline_mod == 'rtk':
        test = pd_train.loc[:, target_col]
    else:
        raise ValueError(f'test baseline_mod {baseline_mod} is not supported.')
    assert test is not None, f"test完成创建"
    return test


def gen_result_err_RMSE(*args):
    results = []
    for i in args:
        results.append(calc_RMSE(i))
    return results


def calc_RMSE(a):
    return np.sqrt(np.mean(np.concatenate(a, axis=0) ** 2))


def add_avg_col_pd(error_pd, rl_distance_pd, or_distance_pd, error_mean_all, rl_distances_mean_all,
                   or_distances_mean_all, error_std_all, rl_distances_std_all, or_distances_std_all):
    num_total_err = np.sum(error_pd.loc['count', :])
    num_total_rl = np.sum(rl_distance_pd.loc['count', :])
    num_total_or = np.sum(or_distance_pd.loc['count', :])
    error_min = np.min(error_pd.loc['min', :])
    error_max = np.max(error_pd.loc['max', :])
    # 准备要拼接的新列数据
    avg_error_data = [
        num_total_err,
        error_mean_all / num_total_err,
        error_std_all / num_total_err,
        error_min,
        0,
        0,
        0,
        error_max,
        'AVG_ERR',
    ]
    avg_rl_distance_data = [
        num_total_rl,
        rl_distances_mean_all / num_total_rl,
        rl_distances_std_all / num_total_rl,
        np.min(rl_distance_pd.loc['min', :]),
        0,
        0,
        0,
        np.max(rl_distance_pd.loc['max', :]),
        'AVG_RL',
    ]
    avg_or_distance_data = [
        num_total_or,
        or_distances_mean_all / num_total_or,
        or_distances_std_all / num_total_or,
        np.min(or_distance_pd.loc['min', :]),
        0,
        0,
        0,
        np.max(or_distance_pd.loc['max', :]),
        'AVG_OR',
    ]

    # 创建新列的 Series，使用原始 DataFrame 的索引
    avg_error_series = pd.Series(data=avg_error_data, index=error_pd.index, name='Avg')
    avg_rl_distance_series = pd.Series(data=avg_rl_distance_data, index=rl_distance_pd.index, name='Avg')
    avg_or_distance_series = pd.Series(data=avg_or_distance_data, index=or_distance_pd.index, name='Avg')

    # 使用 pd.concat 一次性拼接所有新列
    error_pd = pd.concat([error_pd, avg_error_series], axis=1)
    rl_distance_pd = pd.concat([rl_distance_pd, avg_rl_distance_series], axis=1)
    or_distance_pd = pd.concat([or_distance_pd, avg_or_distance_series], axis=1)
    return error_pd, rl_distance_pd, or_distance_pd


def record_pd(error_pd, rl_distance_pd, or_distance_pd, xyz_distance_pd, logdirname, test_type, step, result_type,
              rtk_fixed_test):
    if step is not None:
        error_pd.to_csv(logdirname / f'{test_type}_errors_step={step}_{result_type}_{rtk_fixed_test=}.csv', index=True)
        rl_distance_pd.to_csv(logdirname / f'{test_type}_rl_distances_step={step}_{result_type}_{rtk_fixed_test=}.csv',
                              index=True)
        or_distance_pd.to_csv(logdirname / f'{test_type}_or_distances_step={step}_{result_type}_{rtk_fixed_test=}.csv',
                              index=True)
        xyz_distance_pd.to_csv(
            logdirname / f'{test_type}_xyz_distances_step={step}_{result_type}_{rtk_fixed_test=}.csv', index=True)
    else:
        error_pd.to_csv(logdirname / f'{test_type}_errors_{result_type}_{rtk_fixed_test=}.csv', index=True)
        rl_distance_pd.to_csv(logdirname / f'{test_type}_rl_distances_{result_type}_{rtk_fixed_test=}.csv', index=True)
        or_distance_pd.to_csv(logdirname / f'{test_type}_or_distances_{result_type}_{rtk_fixed_test=}.csv', index=True)
        xyz_distance_pd.to_csv(logdirname / f'{test_type}_xyz_distances_{result_type}_{rtk_fixed_test=}.csv',
                               index=True)


def gen_pd(test, tmp_dic, train_tripIDnum, tripIDlist, result_type, pd_gen, error_pd, rl_distance_pd, or_distance_pd,
           xyz_distance_pd):
    if pd_gen:
        # 准备要拼接的新列
        new_error_col = test['error'].describe().to_frame(name=f'{train_tripIDnum}')
        new_error_col.loc['tripID'] = tripIDlist[train_tripIDnum]
        if "2D" in result_type:
            new_rl_distance_col = test['count_rl_lldistance'].describe().to_frame(name=f'{train_tripIDnum}')
            new_or_distance_col = test['count_or_lldistance'].describe().to_frame(name=f'{train_tripIDnum}')
        else:
            new_rl_distance_col = test['count_rl_distance'].describe().to_frame(name=f'{train_tripIDnum}')
            new_or_distance_col = test['count_or_distance'].describe().to_frame(name=f'{train_tripIDnum}')

        new_rl_distance_col.loc['tripID'] = tripIDlist[train_tripIDnum]
        new_or_distance_col.loc['tripID'] = tripIDlist[train_tripIDnum]
        new_xyz_distance_col = pd.DataFrame.from_dict(tmp_dic, orient='index').loc[:, 0].to_frame(
            name=f'{train_tripIDnum}')

        # 使用 pd.concat 一次性拼接所有新列
        error_pd = pd.concat([error_pd, new_error_col], axis=1)
        rl_distance_pd = pd.concat([rl_distance_pd, new_rl_distance_col], axis=1)
        or_distance_pd = pd.concat([or_distance_pd, new_or_distance_col], axis=1)
        xyz_distance_pd = pd.concat([xyz_distance_pd, new_xyz_distance_col], axis=1)
    else:
        error_pd = pd.DataFrame(test['error'].describe())
        error_pd = error_pd.rename(columns={'error': f'{train_tripIDnum}'})
        error_pd.index.name = 'errors'
        error_pd.loc['tripID'] = tripIDlist[train_tripIDnum]
        if "2D" in result_type:
            rl_distance_pd = pd.DataFrame(test['count_rl_lldistance'].describe())
            rl_distance_pd = rl_distance_pd.rename(columns={'count_rl_lldistance': f'{train_tripIDnum}'})
            rl_distance_pd.index.name = 'rl_lldistance'
            or_distance_pd = pd.DataFrame(test['count_or_lldistance'].describe())
            or_distance_pd = or_distance_pd.rename(columns={'count_or_lldistance': f'{train_tripIDnum}'})
            or_distance_pd.index.name = 'or_lldistance'
        else:
            rl_distance_pd = pd.DataFrame(test['count_rl_distance'].describe())
            rl_distance_pd = rl_distance_pd.rename(columns={'count_rl_distance': f'{train_tripIDnum}'})
            rl_distance_pd.index.name = 'rl_distances'
            or_distance_pd = pd.DataFrame(test['count_or_distance'].describe())
            or_distance_pd = or_distance_pd.rename(columns={'count_or_distance': f'{train_tripIDnum}'})
            or_distance_pd.index.name = 'or_distances'

        rl_distance_pd.loc['tripID'] = tripIDlist[train_tripIDnum]
        or_distance_pd.loc['tripID'] = tripIDlist[train_tripIDnum]
        xyz_distance_pd = pd.DataFrame.from_dict(tmp_dic, orient='index')
        pd_gen = True
    return error_pd, rl_distance_pd, or_distance_pd, xyz_distance_pd, pd_gen


def traj_record(pd_train, baseline_mod, logdirname, tripIDlist, train_tripIDnum, extend_col):
    try:
        pd_record = pd_train[extend_col]
    except Exception as e:
        logging.error(f"{e}")
        raise ValueError(f'test baseline_mod {baseline_mod} is not supported.')
    pd_record.to_csv(logdirname / f'rl_traj_{tripIDlist[train_tripIDnum].replace("/", "_")}.csv', index=True)
