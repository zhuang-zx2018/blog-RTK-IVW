# Author(s):    zhuan
# Date:         2025/9/4
# Time:         16:54

# Your code starts here
from src.utils.package import DictConfig, Path, logging, pickle, pd, re, os, Dict, Any, np


class Data_Pipeline:
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.dir_path = Path(cfg.dir_path)
        self.raw_data_path = Path(cfg.data_dir) / 'raw'
        self.processed_data_path = Path(cfg.data_dir) / 'processed'
        self.interim_data_path = Path(cfg.data_dir) / 'interim'

    def init_env_data(self, data: DictConfig, mode: str = "train"):
        raw_data = {
            'trip_sum_df': None,
            'losfeature': None,
            'data_truth_dic': None,
        }
        for key, file_name in data.items():
            raw_data[key] = self._get_new_data(file_name=file_name)
        if self.cfg.test_for_episode and not (self.cfg.test.enabled and self.cfg.test.all_episodes):
            raw_data = self._filter_tripID_for_episode(raw_data, mode)
        else:
            # case1: 分段测试，不以episode为单位分割训练、测试、验证
            # case2: 开启全episode测试，目的为探测整体数据集情况
            raw_data = self._filter_tripID_for_slice(raw_data, mode)
        env_data = dict(
            data_truth_dic=raw_data['data_truth_dic'],
            trip_sum_df=raw_data['trip_sum_df'],
            losfeature=raw_data['losfeature'],
            trip_openroad=self._fetch_tripID_list(raw_data, tripID_col='tripID', scene='KK'),
            trip_canyon=self._fetch_tripID_list(raw_data, tripID_col='tripID', scene='XG'),
            # trip_highway=raw_data['trip_sum_df'].loc[("GS" in raw_data['trip_sum_df']['Type'])][
            #     'tripID'].values.tolist(),
            trip_forest=self._fetch_tripID_list(raw_data, tripID_col='tripID', scene='SL'),
            trip_overpass=self._fetch_tripID_list(raw_data, tripID_col='tripID', scene='LJQ'),
            trip_full=raw_data['trip_sum_df']['tripID'].values.tolist(),
        )
        for tripID, episode in env_data['data_truth_dic'].items():
            env_data['data_truth_dic'][tripID] = episode.reset_index(drop=True)
            df = env_data['data_truth_dic'][tripID]
            for c in self.cfg.extend_col:
                if c not in df.columns:
                    df[c] = np.nan
        return env_data

    def extract_pattern(self, input_string: str, _map: str):
        """从输入字符串中提取模式"""
        assert _map in ['model_pth', 'env_pth']
        pattern = {
            'model_pth': rf'(^{self.cfg.test.best_model}_.*_Mode={self.cfg.vec_env_mode}.pth$)',
            'env_pth': rf'(^{self.cfg.test.best_env}_.*_Mode={self.cfg.vec_env_mode}.pkl$)',
        }[_map]
        # 在字符串中搜索匹配项
        match = re.search(pattern, input_string)
        if match:
            return match.group(1)
        else:
            return None

    def find_pth(self, _map="model_pth"):
        # 检查目录是否存在
        target_directory = Path(self.cfg.dir_path) / self.cfg.best_model_save_path
        if not os.path.isdir(target_directory):
            print(f"Error: Directory '{target_directory}' not found.")
        else:
            # 遍历目录中的所有文件和子目录
            for filename in os.listdir(target_directory):
                # 使用 re.match() 或 pattern.match()
                # re.match() 只从字符串的开头开始匹配
                result = self.extract_pattern(input_string=filename, _map=_map)
                if result is not None:
                    return result

    @staticmethod
    def _fetch_tripID_list(raw_data: dict, tripID_col: str = 'tripID', scene: str = None):
        df = raw_data['trip_sum_df'][tripID_col]
        return df.loc[df.apply(lambda x: scene in str(x))].values.tolist()

    def _filter_tripID_for_episode(self, raw_data: Dict[str, Any], mode: str = None):
        assert self.cfg.test_for_episode
        assert mode in ["train", "test", "eval"]

        tripID_to_choose = self.cfg.data.tripID_to_choose
        tripID_to_exclude = self.cfg.data.tripID_to_exclude
        raw_data['trip_sum_df'] = raw_data['trip_sum_df'][~raw_data['trip_sum_df']['tripID'].isin(tripID_to_exclude)]
        df = raw_data['trip_sum_df']
        if mode == "train":
            raw_data['trip_sum_df'] = df[~df['tripID'].isin(tripID_to_choose)]
        elif mode in ["test", "eval"]:
            raw_data['trip_sum_df'] = df[df['tripID'].isin(tripID_to_choose)]
        else:
            raise ValueError(f"Invalid mode: {mode}")
        return raw_data

    def _filter_tripID_for_slice(self, raw_data: Dict[str, Any], mode: str = None):
        assert (not self.cfg.test_for_episode) or (self.cfg.test.enabled and self.cfg.test.all_episodes)
        assert mode in ["train", "test", "eval"]
        df = raw_data['trip_sum_df']
        tripID_to_exclude = self.cfg.data.tripID_to_exclude
        raw_data['trip_sum_df'] = df[~df['tripID'].isin(tripID_to_exclude)]
        return raw_data

    def _get_new_data(self, file_name: str):
        file_path = self.dir_path / self.processed_data_path / file_name

        if not file_path.exists():
            logging.error(f'文件未找到: {file_path}')
            raise FileNotFoundError(f'文件未找到: {file_path}')

        suffix = file_path.suffix.lower()
        try:
            if suffix == '.pkl':
                with open(file_path, 'rb') as f:
                    return pickle.load(f)
            elif suffix == '.csv':
                return pd.read_csv(file_path)
            elif suffix == '.json':
                return pd.read_json(file_path)
            else:
                logging.warning(f'不支持的文件格式: {suffix}，请检查文件类型。')
                raise ValueError(f'不支持的文件格式: {suffix}')
        except Exception as e:
            logging.error(f'读取文件 {file_path} 时发生错误: {e}')
            raise
