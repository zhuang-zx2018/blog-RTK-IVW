# Author(s):    zhuan
# Date:         2025/9/4
# Time:         16:38
# Your code starts here
from src.data_pipeline.data_pipeline import Data_Pipeline
from src.model.env.FDESKF import FDESKF, FDESKF_static, FDESKF_CeHuiYuan
from src.model.model.PPO import RecurrentPPO, MyCustomCallback
from src.utils.package import argparse, os, th, np, hydra, DictConfig, DummyVecEnv, nn, \
    VecNormalize, Union, Dict, Any, Path, Monitor, SubprocVecEnv, deepcopy, math, optuna, OmegaConf, logging, \
    datetime as dt, cast, pd, tf
from src.utils.zzx_utils import self_schedule, setup_logging, timing_minutes, seed_torch, cfg_debug


# region === OptunaCallback ===
class OptunaCallback(MyCustomCallback):
    """把 MyCustomCallback 产生的指标上报给 Optuna；必要时触发 prune（早停）。"""

    def __init__(self, *args, trial=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.trial = trial
        self._reported_steps = set()
        self._should_prune = False  # 新增：只记录“应该 prune”的信号
        self._last_report_step = 0  # 新增：上次向 Optuna 报告的环境步数

    # noinspection PyBroadException
    def _on_step(self) -> bool:
        # 先执行原有逻辑（含验证、保存最好模型、日志等）
        cont = super()._on_step()
        if self.trial is not None:

            try:
                real_step = int(getattr(self.model, 'num_timesteps', 0))
                # 将“上报步数”对齐到 eval_freq 的下一个网格（或就用下取整也可）
                grid = int(self.eval_freq)
                # 若刚越过 rung，用下取整能把键落在精确 rung 上（与全体 trial 一致）
                step = (real_step // grid) * grid
            except Exception as e:
                step = -1
                logging.error(f"{e}")

            # 按“环境步数差值”来节流上报频率（而不是 step % eval_freq）
            if step - self._last_report_step < self.eval_freq:
                return cont
            self._last_report_step = step

            # if step % self.eval_freq != 0:
            #     return cont

            val = self.last_result_dict.get(self.cfg.result_type, np.nan)
            is_finite = np.isfinite(val)
            try:
                if is_finite:
                    float_val = float(val)
                else:
                    float_val = np.nan
                    logging.warning(f"\nval is not finite at step {step}")
            except Exception as e:
                float_val = np.nan
                logging.error(f"{e}")

            # 每个 _reported_steps 汇报一次，避免刷屏
            if step not in self._reported_steps and is_finite:
                self._reported_steps.add(step)
                try:
                    self.trial.report(float_val, step=step)  # 改：以env步数作为 TrialStep
                    if self.trial.should_prune():
                        logging.info(f"\nTrial should be pruned at step {step}")
                        self._should_prune = True
                        return False  # 让 learn() 跳出 while 循

                except Exception as e:
                    logging.error(f"{e}")
        return cont


# endregion
# region === Trainer ===


class General_Trainer:
    def __init__(self, cfg: DictConfig):

        self.callback = None
        self.switch = None
        self.cfg = cfg
        if not self.cfg.is_multi_gpu:
            Date = dt.now().strftime('%Y-%m-%d')
            Time = dt.now().strftime('%H-%M-%S')
            self.cfg.log_path = f"logs/train/{Date}/{Time}/gpu={self.cfg.gpu_id}_ex={self.cfg.ex}"
            self.cfg.test_path = None
            self.cfg.tensorboard_log_path = f"logs/train/{Date}/{Time}/tensorboard"
            self.cfg.best_model_save_path = f'results/best_model/{Date}/{Time}/gpu={self.cfg.gpu_id}_ex={self.cfg.ex}'
        self.model = None
        self.training_env = None
        self.eval_env = None
        self.args = argparse.Namespace()

    def learn(self, trial=None):
        log_path = Path(self.cfg.dir_path) / self.cfg.log_path
        self.model.eval_env = self.eval_env
        if trial is None:
            callback = MyCustomCallback(
                model=self.model, eval_env=self.eval_env, cfg=self.cfg,
                cfg_mode=self.cfg.train, verbose=self.cfg.verbose,
                args=self.args)
        else:
            callback = OptunaCallback(
                model=self.model, eval_env=self.eval_env, cfg=self.cfg,
                cfg_mode=self.cfg.train, verbose=self.cfg.verbose,
                args=self.args, trial=trial)
        self.callback = callback
        self.model.learn(log_path=log_path, callback=callback, eval_env=self.eval_env, **self.cfg.train)
        # 返回回调里记录的“本轮最好指标”，让 objective() 能拿到
        metric = getattr(callback, self.cfg.tuning.task, None)
        should_prune = getattr(callback, '_should_prune', False)
        return metric, should_prune

    def gen_env_dynamic_args(self, mode, **kwargs) -> Dict[str, Any]:
        data_pipeline = Data_Pipeline(cfg=self.cfg)
        env_data = data_pipeline.init_env_data(data=self.cfg.data.processed_data, mode=mode)
        tripIDlist = env_data[self.cfg.env.train_env.triptype]
        tripID_range = [0, int(np.ceil((len(tripIDlist) - 1)))]
        dynamic_args = {
            'tripID_range': tripID_range,
            'env_data': env_data,
            'cfg': self.cfg,
        }
        return dynamic_args

    def gen_training_env(self, env_yaml: DictConfig, **kwargs) -> Union[DummyVecEnv, VecNormalize]:
        env = [self.make_env_for_train(env_yaml, mode="train", **kwargs) for _ in
               range(self.cfg.train.training_envs)]
        if self.cfg.train.training_envs > 1:
            env = SubprocVecEnv(env, start_method=self.cfg.start_method)
            logging.info("Wrapping the training env in a SubprocVecEnv.")
        elif self.cfg.train.training_envs == 1:
            env = DummyVecEnv(env)
            logging.info("Wrapping the training env in a DummyVecEnv.")
        else:
            env = None
        env = self.process_env(env)
        return env

    def gen_eval_env(self, env_yaml: DictConfig, **kwargs):
        env = [self.make_env_for_train(env_yaml, mode="eval", **kwargs)]
        env = DummyVecEnv(env)
        logging.info("Wrapping the eval env in a DummyVecEnv.")
        env = self.process_env(env)
        return env

    def _gen_env(self, env_yaml: DictConfig, mode: str, **kwargs):
        """
        参数传入静态参数与数据，函数内生成动态参数，返回结果
        :return:
        """
        self.args.env_dynamic_args = self.gen_env_dynamic_args(mode, **kwargs)
        self.args.env_static_args = env_yaml
        self.args.env_args = dict(
            **self.args.env_dynamic_args,
            **self.args.env_static_args,
        )
        assert self.cfg.envmod in self.cfg.env_class.keys()
        env_class = {
            'FDESKF': FDESKF,
            'FDESKF_static': FDESKF_static,
            'FDESKF_CeHuiYuan': FDESKF_CeHuiYuan,
        }[self.cfg.envmod]
        env = env_class(**self.args.env_args)
        env = Monitor(env)
        return env

    # —— 顶层工厂：返回可 pickling 的可调用对象（而非 lambda） ——
    def make_env_for_train(self, env_yaml: DictConfig, mode: str, **kwargs):
        def _thunk():
            return self._gen_env(env_yaml, mode, **kwargs)

        return _thunk

    def gen_tensorboard_log_path(self, dir_path: str):
        tensorboard_log = f'{dir_path}/' \
                          f'GPU={self.cfg.gpu_id}_Ex={self.cfg.ex}'
        print(tensorboard_log)
        return tensorboard_log

    def gen_model_dynamic_args(self, **kwargs):
        self.args.log_args = dict(
            dir_path=Path(self.cfg.dir_path) / self.cfg.tensorboard_log_path,
        )
        logs_dir = self.gen_tensorboard_log_path(**self.args.log_args)
        if self.cfg.schedule.enabled:
            learning_rate = self_schedule(self.cfg, self.cfg.schedule.lr)
            critic_learning_rate = self_schedule(self.cfg, self.cfg.schedule.clr)
            clip_range = self_schedule(self.cfg, self.cfg.schedule.cr)
            # clip_range_vf = self_schedule(self.cfg, self.cfg.schedule.cr_vf)
            ent_coef = self_schedule(self.cfg, self.cfg.schedule.ent)
            vf_coef = self_schedule(self.cfg, self.cfg.schedule.vf)
            target_kl = self_schedule(self.cfg, self.cfg.schedule.tkl)

        else:
            learning_rate = self.cfg.schedule.params.learning_rate  # 在optuna_trial里替换
            critic_learning_rate = self.cfg.schedule.params.critic_learning_rate
            clip_range = self.cfg.schedule.params.clip_range
            # clip_range_vf = self.cfg.tuning.params.clip_range_vf
            ent_coef = self.cfg.schedule.params.ent_coef
            vf_coef = self.cfg.schedule.params.vf_coef
            target_kl = self.cfg.schedule.params.target_kl
        dynamic_args = {
            'env': kwargs['env'] if 'env' in kwargs else None,
            'learning_rate': learning_rate,
            'critic_learning_rate': critic_learning_rate,
            'clip_range': clip_range,
            # 'clip_range_vf': clip_range_vf,
            'ent_coef': ent_coef,
            'vf_coef': vf_coef,
            'tensorboard_log': logs_dir,
            'target_kl': target_kl,
            'policy_kwargs': {
                'net_arch': [
                    dict(pi=list(self.cfg.module.policy.pi),
                         vf=list(self.cfg.module.policy.vf))],
                'activation_fn': getattr(nn, self.cfg.module.policy.activation_fn),
                'lstm_hidden_size': self.cfg.module.policy.lstm_hidden_size,
                'n_lstm_layers': self.cfg.module.policy.n_lstm_layers,
                'use_expln': self.cfg.module.policy.use_expln,
                'log_std_init': self.cfg.module.policy.log_std_init,
                'squash_output': self.cfg.module.policy.squash_output,
            },
            'cfg': self.cfg,
        }
        return dynamic_args

    def gen_model(self):
        self.args.model_dynamic_args = self.gen_model_dynamic_args(env=self.training_env)
        self.args.model_static_args = self.cfg.module.RPPO
        self.args.model_args = dict(
            # model_data,
            **self.args.model_dynamic_args,
            **self.args.model_static_args,
        )
        # model_type = dict() TODO : 扩展更多模型类型
        model = RecurrentPPO(**self.args.model_args)
        if self.cfg.train.read_pth:
            model_pth = Path(self.cfg.train.model_pth)
            assert model_pth.is_file()
            model.load(path=model_pth, env=self.training_env)
            logging.info(f"Load model from {model_pth}")
        return model

    def initialize_eval_env(self):
        self.eval_env.training = False
        if self.switch.get('norm_obs'):
            self.eval_env.norm_obs = self.switch.get('norm_obs')
            self.eval_env.obs_rms = self.training_env.obs_rms
        if self.switch.get('norm_reward'):
            self.eval_env.ret_rms = self.training_env.ret_rms
            self.eval_env.norm_reward = self.switch.get('norm_reward')
        self.eval_env.seed(self.cfg.module.RPPO.seed)
        _ = self.eval_env.reset()

    def process_env(self, venv):
        self.switch = {
            'None_None': {
                'norm_obs': False,
                'norm_reward': False,
            },
            'obs_None': {
                'norm_obs': True,
                'norm_reward': False,
            },
            'None_rwd': {
                'norm_obs': False,
                'norm_reward': True,
            },
            'obs_rwd': {
                'norm_obs': True,
                'norm_reward': True,
            },
        }[self.cfg.vec_env_mode]
        if self.cfg.train.read_pth:
            env_pth = Path(self.cfg.train.env_pth)
            assert env_pth.is_file()
            venv = VecNormalize.load(env_pth.as_posix(), venv)
            logging.info(f"Load env from {env_pth}")
        else:
            venv = VecNormalize(venv=venv, training=True, **self.switch)
        return venv

    def initialize_training_env(self):
        self.training_env.seed(self.cfg.module.RPPO.seed)


# endregion
# region === Tester ===
class General_Tester(General_Trainer):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)
        self.cfg = cfg
        self.switch = None
        self.model = None
        self.training_env = None
        self.eval_env = None
        self.args = argparse.Namespace()
        if not self.cfg.is_multi_gpu:
            Date = dt.now().strftime('%Y-%m-%d')
            Time = dt.now().strftime('%H-%M-%S')
            self.cfg.log_path = f"logs/test/{Date}_{Time}/{self.cfg.test.model_pth.split('/')[-1]}/BestModel_{self.cfg.test.FDESKF_testmod}"
            self.cfg.test_path = f"results/test/{Date}_{Time}/{self.cfg.test.model_pth.split('/')[-1]}/Envmod={self.cfg.envmod}_Test4Episode={self.cfg.test_for_episode}_{self.cfg.test.FDESKF_testmod}"
            # self.cfg.tensorboard_log_path = f"logs/test/tensorboard"
            # self.cfg.best_model_save_path = f'results/best_model/gpu={cfg.gpu_id}_mode={self.cfg.vec_env_mode}'
        self.callback = None
        self.tripID_range = None
        self.test_trip = 0
        self.test_env = None
        self.data_pipeline = Data_Pipeline(cfg)
        self.env_data = self.data_pipeline.init_env_data(data=self.cfg.data.processed_data, mode="test")
        self.args = argparse.Namespace()
        self.model_raw_pth = Path(cfg.dir_path) / Path(cfg.best_model_save_path)
        self.verbose = cfg.verbose
        # 设置样式
        self.tqdm_config = {
            'desc': "总任务",
            'position': 0,
            'unit': "iter",
            'colour': "cyan",  # 将进度条颜色设置为青色
            'bar_format': "{desc}: {percentage:3.0f}% |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        }

    def gen_env_dynamic_args(self, **kwargs) -> Dict[str, Any]:
        self.tripID_range = [self.test_trip, self.test_trip]  # 某场景下，一条一条地测试轨迹
        dynamic_args = {
            'tripID_range': self.tripID_range,
            'triptype': kwargs['triptype'] if 'triptype' in kwargs.keys() else 'trip_full',
            'env_data': self.env_data,
            'cfg': self.cfg,
        }
        return dynamic_args

    # def gen_model_dynamic_args(self, **kwargs):
    #     self.args.log_args = dict(
    #         dir_path=Path(self.cfg.dir_path) / self.cfg.tensorboard_log_path,
    #     )
    #     logs_dir = self.gen_tensorboard_log_path(**self.args.log_args)
    #     if self.cfg.schedule.enabled:
    #         learning_rate = self_schedule(self.cfg, self.cfg.schedule.lr)
    #         clip_range = self_schedule(self.cfg, self.cfg.schedule.cr)
    #         # clip_range_vf = self_schedule(self.cfg, self.cfg.schedule.cr_vf)
    #         ent_coef = self_schedule(self.cfg, self.cfg.schedule.ent)
    #         vf_coef = self_schedule(self.cfg, self.cfg.schedule.vf)
    #         target_kl = self_schedule(self.cfg, self.cfg.schedule.tkl)
    #     else:
    #         learning_rate = self.cfg.schedule.params.learning_rate  # 在optuna_trial里替换
    #         clip_range = self.cfg.schedule.params.clip_range
    #         # clip_range_vf = self.cfg.schedule.params.clip_range_vf
    #         ent_coef = self.cfg.schedule.params.ent_coef
    #         vf_coef = self.cfg.schedule.params.vf_coef
    #         target_kl = self.cfg.schedule.params.target_kl
    #     dynamic_args = {
    #         'env': self.test_env,
    #         'learning_rate': learning_rate,
    #         'clip_range': clip_range,
    #         # 'clip_range_vf': clip_range_vf,
    #         'ent_coef': ent_coef,
    #         'vf_coef': vf_coef,
    #         'tensorboard_log': logs_dir,
    #         'target_kl': target_kl,
    #         'policy_kwargs': {
    #             'net_arch': [
    #                 dict(pi=[self.cfg.module.policy.pi_network_unit for _ in range(self.cfg.module.policy.pi_laynum)],
    #                      vf=[self.cfg.module.policy.vf_network_unit for _ in range(self.cfg.module.policy.vf_laynum)])],
    #             'activation_fn': getattr(nn, self.cfg.module.policy.activation_fn),
    #             'lstm_hidden_size': self.cfg.module.policy.lstm_hidden_size,
    #             'n_lstm_layers': self.cfg.module.policy.n_lstm_layers,
    #             'use_expln': self.cfg.module.policy.use_expln,
    #         },
    #         'cfg': self.cfg,
    #     }
    #     return dynamic_args

    def gen_model(self, model_pth: Path = None) -> RecurrentPPO:
        self.args.model_dynamic_args = self.gen_model_dynamic_args(env=self.test_env)
        self.args.model_static_args = self.cfg.module.RPPO
        self.args.model_args = dict(
            # model_data,
            **self.args.model_dynamic_args,
            **self.args.model_static_args,
        )
        # model_type = dict() TODO : 扩展更多模型类型
        model = RecurrentPPO(**self.args.model_args)
        if not model_pth.is_file():
            model_pth = self.model_raw_pth / self.data_pipeline.find_pth("model_pth")
        model.load(path=model_pth, env=self.test_env)
        logging.info(f"Load model from {model_pth}")
        return model

    def gen_test_env(self, env_yaml: DictConfig, **kwargs) -> Union[DummyVecEnv, VecNormalize]:
        """
        参数传入静态参数与数据，函数内生成动态参数，返回结果
        :return:
        """
        self.args.env_dynamic_args = self.gen_env_dynamic_args(**kwargs)
        self.args.env_static_args = env_yaml
        self.args.env_args = dict(
            **self.args.env_dynamic_args,
            **self.args.env_static_args,
        )
        assert self.cfg.envmod in self.cfg.env_class.keys()
        env_class = {
            'FDESKF': FDESKF,
            'FDESKF_static': FDESKF_static,
            'FDESKF_CeHuiYuan': FDESKF_CeHuiYuan,
        }[self.cfg.envmod]
        env = env_class(**self.args.env_args)
        env = Monitor(env)
        logging.info("Wrapping the env with a `Monitor` wrapper")
        env = DummyVecEnv([lambda: env])
        logging.info("Wrapping the env in a DummyVecEnv.")
        self.switch = {
            'None_None': {
                'norm_obs': False,
                'norm_reward': False,
            },
            'obs_None': {
                'norm_obs': True,
                'norm_reward': False,
            },
            'None_rwd': {
                'norm_obs': False,
                'norm_reward': True,
            },
            'obs_rwd': {
                'norm_obs': True,
                'norm_reward': True,
            },
        }[self.cfg.vec_env_mode]
        env = VecNormalize(env, training=False, **self.switch)
        env = self.process_env(env, path=self.cfg.test.env_pth)
        return env

    def process_env(self, venv, **kwargs) -> Union[DummyVecEnv, VecNormalize]:
        env_pth = Path(kwargs['path'] if 'path' in kwargs else None)
        if not env_pth.is_file():
            env_pth = self.model_raw_pth / self.data_pipeline.find_pth("env_pth")
        venv = VecNormalize.load(env_pth.as_posix(), venv)
        venv.training = False
        unwrap_env = cast(FDESKF, venv.venv.envs[0].env)
        unwrap_env.__init__(**self.args.env_args)
        return venv

    def gen_callback(self) -> MyCustomCallback:
        return MyCustomCallback(model=self.model, eval_env=self.test_env, cfg=self.cfg, cfg_mode=self.cfg.test,
                                verbose=self.cfg.verbose, args=self.args)

    def record_results(self, results: pd.DataFrame) -> None:
        self.callback.record_results(results, file_pth=Path(self.cfg.dir_path) / self.cfg.test_path)

    def on_test_end(self) -> None:
        self.callback.on_test_end()

    def collecting_features(self, results: Dict[str, Any]) -> None:
        method_map = {
            'async_triptype': self.callback.async_triptype_collecting_features,
            'single_env': self.callback.single_env_collecting_features,
            'async_episode': self.callback.async_episode_collecting_features,
        }[self.cfg.test.method_mode]
        method_map(results)

    def calc_results(self, results: Dict[str, Any]) -> None:
        self.callback.calc_results(results)


class General_Transformer(General_Tester):
    def __init__(self, *args, **kwargs):
        super(General_Transformer, self).__init__(*args, **kwargs)

    def process_env(self, venv, **kwargs) -> Union[DummyVecEnv, VecNormalize]:
        env_pth = Path(self.cfg.transform.env_pth)
        if not env_pth.is_file():
            env_pth = self.model_raw_pth / self.data_pipeline.find_pth("env_pth")
        venv = VecNormalize.load(env_pth.as_posix(), venv)
        venv.training = False
        unwrap_env = cast(FDESKF, venv.venv.envs[0].env)
        unwrap_env.__init__(**self.args.env_args)
        return venv

    def transform(self):
        intput_dim = None
        output_dim = None
        lstm_hidden_dim = None
        model = self.model
        model_params = {}
        model_params_numpy_weight = {}
        model_params_numpy_bias = {}
        MLP_weight, MLP_bias = [], []  # 单独保存一份MLP
        layer_mlp_extractor = 0  # mlp_extractor 层数
        hidden_mlp_extractor = []  # mlp_extractor 隐藏层数
        '''======================获取对应网络层权重======================'''
        for name, param in model.policy.named_parameters():
            if ('value' not in name) and ('critic' not in name):
                model_params[name] = param.data
                if 'weight' in name:  # 权重参数需要转置一下
                    model_params_numpy_weight[name] = model_params[name].cpu().detach().numpy().transpose(1, 0)
                    if 'mlp_extractor' in name:
                        MLP_weight.append(name)
                else:
                    model_params_numpy_bias[name] = model_params[name].cpu().detach().numpy()
                    if 'mlp_extractor' in name:
                        MLP_bias.append(name)

                # 维度统计
                if 'lstm_actor.weight_ih_l0' in name:
                    intput_dim = model_params_numpy_weight[name].shape[0]  # 获取输入维度大小
                if 'lstm_actor.weight_hh_l0' in name:
                    lstm_hidden_dim = int(model_params_numpy_weight[name].shape[1] / 4)  # 四个门的lstm输入维度大小
                if ('mlp_extractor.policy_net' in name) and ('weight' in name):
                    hidden_mlp_extractor.append(model_params_numpy_weight[name].shape[1])  # 获取mlp维度大小
                    layer_mlp_extractor += 1
                if ('action_net' in name) and ('weight' in name):
                    output_dim = model_params_numpy_weight[name].shape[1]

            # 将ih_bias转换为一个二维数组，形状为(1, 隐藏维度)
        ih_bias_reshaped = model_params_numpy_bias['lstm_actor.bias_ih_l0'].reshape(1, -1)
        # 注意axis参数，我们需要沿着第一个维度（行方向）进行拼接
        pytorch_all_ih_l0 = np.concatenate((model_params_numpy_weight['lstm_actor.weight_ih_l0'], ih_bias_reshaped),
                                           axis=0)

        '''======================搭建tf模型并赋予权重======================'''
        # from tf.keras.models import Sequential
        tensorflow_model = tf.keras.models.Sequential()
        tensorflow_model.add(tf.keras.layers.Input(name="input", batch_input_shape=(1, 1, intput_dim + 1)))
        tensorflow_model.add(tf.keras.layers.LSTM(lstm_hidden_dim, return_sequences=False, use_bias=True,
                                                  stateful=True))  # , stateful=False
        for i in range(layer_mlp_extractor):
            tensorflow_model.add(tf.keras.layers.Dense(hidden_mlp_extractor[i], activation=tf.nn.tanh))
        tensorflow_model.add(tf.keras.layers.Dense(output_dim))

        layer_cnt = 0  # MLP层数设置
        for layer in range(len(model_params_numpy_weight) - 1):
            if layer == 0:  # 输入层和LSTM权重
                tensorflow_model.layers[layer].set_weights([
                    pytorch_all_ih_l0, model_params_numpy_weight['lstm_actor.weight_hh_l0'],
                    model_params_numpy_bias['lstm_actor.bias_hh_l0']])
            elif layer == (len(model_params_numpy_weight) - 2):  # 输出层权重
                tensorflow_model.layers[layer].set_weights(
                    [model_params_numpy_weight['action_net.weight'], model_params_numpy_bias['action_net.bias'], ])
            else:
                tensorflow_model.layers[layer].set_weights([model_params_numpy_weight[MLP_weight[layer_cnt]],
                                                            model_params_numpy_bias[MLP_bias[layer_cnt]], ])
                layer_cnt = layer_cnt + 1

        tensorflow_model.summary()
        tensorflow_model.save(f"{self.cfg.transform.save_path}")
        print('Model from pytorch to tensorflow finished')


# endregion
# region === Tuner ===
# noinspection PyBroadException
class General_Tuner(General_Trainer):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

    def build_pruner(self):
        cfg = self.cfg
        name = str(cfg.tuning.get('pruner', 'median')).lower()

        if name in ('hyperband', 'hb'):
            # 允许 'auto' 或 int；传给 Optuna 原样即可
            min_resource = cfg.tuning.get('hb_min_resource', 'auto') // 9
            max_resource = cfg.tuning.get('hb_max_resource', 'auto')
            reduction_factor = int(cfg.tuning.get('hb_reduction_factor', 3))
            # 注意对齐rung序列 # rung序列 。例如当 hb_min_resource=1、hb_reduction_factor=6 时，rung 大致是：1, 6, 36, 216, 1296, 7776, 46656, 279936 ...。
            # 计算公式 The number of brackets = floor(log_{reduction_factor}(max_resource / min_resource)) + 1.
            # 参考网站： https://optuna.readthedocs.io/zh-cn/stable/reference/generated/optuna.pruners.HyperbandPruner.html
            # bootstrap_count = int(cfg.tuning.get('hb_bootstrap_count', 0))
            return optuna.pruners.HyperbandPruner(
                min_resource=min_resource,  # 'auto' 或 int(>=1)
                max_resource=max_resource,  # 'auto' 或 int(>=min_resource)
                reduction_factor=reduction_factor,  # 常见 4~6
                # bootstrap_count=bootstrap_count,  # 0 即可
            )

        elif name in ('sha', 'successive_halving'):
            min_resource = cfg.tuning.get('sha_min_resource', 'auto')
            reduction_factor = int(cfg.tuning.get('sha_reduction_factor', 3))
            min_es_rate = int(cfg.tuning.get('sha_min_early_stopping_rate', 0))

            return optuna.pruners.SuccessiveHalvingPruner(
                min_resource=min_resource,  # 'auto' 或 int
                reduction_factor=reduction_factor,
                min_early_stopping_rate=min_es_rate,
            )

        elif name in ('median', 'median_pruner'):
            return optuna.pruners.MedianPruner(
                n_startup_trials=int(cfg.tuning.get('n_startup_trials', 5)),
                n_warmup_steps=int(cfg.tuning.get('n_warmup_steps', 10_000) * 0.1),
                interval_steps=int(cfg.tuning.get('interval_steps', 5_000) * 0.05),
            )

        elif name in ('none', 'nop', 'disabled'):
            return optuna.pruners.NopPruner()

        else:
            raise ValueError(f"Unknown pruner: {name}")

    def optuna_study(self):
        # region == 学习配置 ==
        cfg = self.cfg
        # excel_rows = []
        # sampler & pruner中断器

        # 为不同 GPU 进程设置不同采样器种子；并开启并行防重复
        sampler_seed = int(cfg.tuning.get('seed_base', 42)) + int(cfg.gpu_id)
        sampler = optuna.samplers.TPESampler(
            seed=sampler_seed,
            n_startup_trials=int(cfg.tuning.get('n_startup_trials', 10)),
            multivariate=True,  # 可选：更强地联合采样（适合多参）
            constant_liar=True  # 关键：并行时减少重复参数
        )

        pruner = self.build_pruner()
        storage = optuna.storages.RDBStorage(
            url=cfg.tuning.get('storage', None),
            engine_kwargs={"connect_args": {"timeout": 60.0}}  # 写锁等待
        )
        study = optuna.create_study(
            study_name=cfg.tuning.get('study_name', 'ppo_recurrent_tuning'),
            direction=cfg.tuning.get('direction', 'maximize'),
            sampler=sampler, pruner=pruner,
            storage=storage,
            load_if_exists=cfg.tuning.get('load_if_exists', True),
        )

        # endregion
        # region == 学习目标 ==
        def objective(trial: "optuna.trial.Trial"):
            # region = 目标配置 =
            # t0 = time.time()
            # 每个 trial 独立复制一份 cfg，避免污染
            cfg_trial = deepcopy(cfg)

            # 关闭 schedule（否则建议值会被 schedule 覆盖）
            if cfg_trial.get('tuning') and cfg_trial.tuning.get('overwrite_schedule', True):
                try:
                    cfg_trial.schedule.enabled = False
                except Exception:
                    logging.warning("cfg_trial.schedule.enabled=False not set")

            # 唯一试验名、seed 与时长
            try:
                cfg_trial.ex = f"Optuna_tune_{trial.number}"
            except Exception:
                logging.warning("cfg_trial.ex not found")

            try:
                base_seed = int(cfg_trial.module.RPPO.seed)
            except Exception:
                base_seed = cfg_trial.tuning.get('seed_base', 42)
            try:
                # cfg_trial.module.RPPO.seed = int(base_seed) + int(trial.number)
                cfg_trial.module.RPPO.seed = int(base_seed)
            except Exception:
                logging.warning("cfg_trial.module.RPPO.seed not set")

            try:
                cfg_trial.train.total_timesteps = cfg_trial.tuning.get('trial_timesteps', 300)
                if hasattr(cfg_trial.train, 'eval_freq'):
                    # 特别注意，eval_freq小于num_timesteps时确保num_timesteps % eval_freq=0
                    # eval_freq大于num_timesteps时确保num_timesteps % eval_freq ！=0
                    cfg_trial.train.eval_freq = max(1, int(cfg_trial.train.total_timesteps // 9))
                    # 注意对齐rung 序列 # rung序列 。例如当 hb_min_resource=1、hb_reduction_factor=3 时，rung 大致是：1,3,9,27
            except Exception:
                logging.warning("cfg_trial.train.total_timesteps not set")
            # endregion
            # region = 试验空间 =
            # =============== 试验空间（可删改/扩展）================
            sfloat = lambda n, lo, hi, log=False: trial.suggest_float(n, lo, hi, log=log)
            # sint = lambda n, lo, hi, step=1: trial.suggest_int(n, lo, hi, step=step)
            scat = lambda n, ch: trial.suggest_categorical(n, ch)

            # ==== 更新跨度选项 ====
            cfg_trial.schedule.enabled = False
            try:
                cfg_trial.schedule.params.learning_rate = sfloat('lr', lo=1e-5, hi=3e-4, log=True)
                # cfg_trial.schedule.params.critic_learning_rate = sfloat('clr', 3e-4, 1e-3, log=True)

                # cfg_trial.module.RPPO.n_epochs = scat('n_epochs', [3, 5])
                # cfg_trial.tuning.params.clip_range = sfloat('clip_range', 0., 0.5)
                # cfg_trial.tuning.params.clip_range_vf = sfloat('clip_range_vf', 0., 1.)
                # cfg_trial.tuning.params.target_kl = sfloat('target_kl', 1e-4, 1e-2, log=False)
                # cfg_trial.env.train_env.traj_len = scat('traj_len', [5, 12, 18])
                # cfg_trial.env.eval_env.traj_len = cfg_trial.env.train_env.traj_len
                # except Exception as e:
                #     logging.warning(f"tuning.py: 缺少参数 {e}")

                # ==== 稳定性选项 =============
                # try:
                # cfg_trial.train.training_envs = scat('training_env', [4, 8])
                # cfg_trial.module.RPPO.n_steps = scat('n_steps', [1024, 853])
                # cfg_trial.module.RPPO.batch_size = scat('batch_size', [128, 256, 512])
                # cfg_trial.module.RPPO.gamma = sfloat('gamma', 0.985, 0.999)
                # cfg_trial.module.RPPO.gae_lambda = sfloat('gae_lambda', 0.96, 0.98)
                # cfg_trial.tuning.params.vf_coef = sfloat('vf_coef', 1e-2, 1e2, log=True)  # 慎用！否则critic很难学到
                # cfg_trial.module.RPPO.max_grad_norm = sfloat('max_grad_norm', 0.4, 0.7)
            except Exception as e:
                logging.warning(f"tuning.py: 缺少参数 {e}")

            # ==== 探索选项 =============
            try:
                # cfg_trial.tuning.params.ent_coef = sfloat('ent_coef', 1e-5, 1e-2, log=True)  # 慎用！否则critic很难学到
                cfg_trial.module.RPPO.use_sde = scat('use_sde', [True, False])
                cfg_trial.module.RPPO.sde_sample_freq = scat('sde_sample_freq', [32, 64, 128, 256])
                cfg_trial.module.policy.log_std_init = sfloat('log_std_init', lo=-2.0, hi=-0.5)
                # cfg_trial.module.policy.squash_output = scat('squash_output', [True, False])
                # cfg_trial.env.train_env.noise_scale_dic['R'] = sfloat('R', 2, 4, log=False)
                # cfg_trial.env.train_env.noise_scale_dic['Q'] = sfloat('Q', 2, 4., log=True)
                # cfg_trial.env.train_env.noise_scale_dic['K'] = sfloat('K', 0.4, 0.95, log=False)
                # cfg_trial.env.train_env.noise_scale_dic['P_fix'] = sfloat('P_fix', 1e-2, 1, log=True)
                # cfg_trial.env.eval_env.noise_scale_dic['R'] = cfg_trial.env.train_env.noise_scale_dic['R']
                # cfg_trial.env.eval_env.noise_scale_dic['Q'] = cfg_trial.env.train_env.noise_scale_dic['Q']
                # cfg_trial.env.eval_env.noise_scale_dic['K'] = cfg_trial.env.train_env.noise_scale_dic['K']
                # cfg_trial.env.eval_env.noise_scale_dic['P_fix'] = cfg_trial.env.train_env.noise_scale_dic['P_fix']
                # cfg_trial.env.eval_env.state_action_scale = cfg_trial.env.train_env.state_action_scale

            except Exception as e:
                logging.warning(f"tuning.py: 缺少参数 {e}")

            # policy 架构
            # try:
            #     cfg_trial.module.policy.pi_network_unit = scat('pi_units', [256, 512, 1024])
            #     cfg_trial.module.policy.pi_laynum = scat('pi_layers', [2, 4, 8])
            #     cfg_trial.module.policy.vf_network_unit = scat('vf_units', [256, 512, 1024])
            #     cfg_trial.module.policy.vf_laynum = scat('vf_layers', [2, 4, 8])
            # except Exception as e:
            #     logging.warning(f"tuning.py: 缺少参数 {e}")
            # endregion
            # region = 目标实例 =
            logging.info(f"\n======================= tuning.py: 搜索参数 {trial.number} ==============================")
            logging.info(f"可见的GPU: {cfg_trial.gpu_id}")
            logging.info(OmegaConf.to_yaml(trial.params, resolve=True))
            logging.info(f"\n======================= tuning.py: 搜索参数 {trial.number} ==============================")
            # ===== 构建并运行单个 trial =====
            cfg_trial.tuning.trial_num = trial.number
            trainer = General_Trainer(cfg=cfg_trial)
            trainer.training_env = trainer.gen_training_env(env_yaml=cfg_trial.env.train_env)
            trainer.initialize_training_env()
            trainer.eval_env = trainer.gen_eval_env(env_yaml=cfg_trial.env.eval_env)
            trainer.initialize_eval_env()
            trainer.model = trainer.gen_model()
            metric = None
            should_prune = None
            try:
                metric, should_prune = trainer.learn(trial=trial)
            except Exception as e:
                metric = None
                should_prune = None
                logging.error(f"tuning.py: 训练过程异常 {e}")
            finally:
                # —— 双保险清理（即便出现异常）——
                try:
                    trainer.callback.on_training_end()
                except Exception as e:
                    logging.warning(f"tuning.py: 回调清理失败 {e}")

                # 2) 关闭环境（训/评），兼容 DummyVecEnv / SubprocVecEnv / VecNormalize
                for env_name in ('training_env', 'eval_env'):
                    env = getattr(trainer, env_name, None)
                    if env is not None:
                        try:
                            if hasattr(env, 'close'):
                                env.close()
                        except Exception as e:
                            logging.warning(f"cleanup: {env_name}.close failed: {e}")
                        try:
                            # 释放 VecNormalize 包装的底层引用（若有）
                            if hasattr(env, 'venv') and hasattr(env.venv, 'close'):
                                env.venv.close()
                        except Exception as e:
                            logging.warning(f"cleanup: {env_name}.venv.close failed: {e}")

                try:
                    if hasattr(trainer.model.writer, 'close'):
                        trainer.model.writer.close()
                except Exception as e:
                    logging.warning(f"tuning.py: 日志关闭失败 {e}")

                # 4) 断开强引用，利于 GC
                try:
                    trainer.model = None
                    trainer.training_env = None
                    trainer.eval_env = None
                    trainer.callback = None
                    del trainer
                except Exception:
                    logging.warning(f"tuning.py: 断开强引用失败")

                import gc
                gc.collect()

                try:
                    if th.cuda.is_available():
                        th.cuda.empty_cache()
                        th.cuda.synchronize()
                except Exception as e:
                    logging.warning(f"cleanup: cuda empty_cache/sync failed: {e}")

            # main.py — General_Tuner.optuna_study 内 objective(...) 的末尾
            if should_prune:
                # 仅当 pruner 要求时剪枝
                raise optuna.exceptions.TrialPruned()

            # 若最终 metric 缺失，回退到 trial 的最近一次中间值
            if metric is None or not (isinstance(metric, (int, float)) and math.isfinite(metric)):
                # 没有任何中间值，就返回一个极差值，但不强制剪枝
                metric = -np.inf

            return float(metric)
            # endregion

        # endregion
        # region == 学习开始 ==
        study.optimize(
            objective,
            n_trials=cfg.tuning.get('n_trials', 20),
            timeout=cfg.tuning.get('timeout', None),
            gc_after_trial=True,
            show_progress_bar=cfg.tuning.get('progress_bar', True),
            n_jobs=cfg.tuning.get('n_jobs', 1),
        )
        return study
        # endregion


# endregion
# region === Reader ===
class General_Reader(General_Trainer):
    def __init__(self, cfg: DictConfig):
        super().__init__(cfg)

    def read_db(self,
                db_path: str = "sqlite:////mnt/sdb/home/dingweizu/zhuangzx/HAIGE_KF_Refactoring/results/RL_optuna/ppo.db",
                study_name: str = "ppo_recurrent_tuning",
                read_lines_num: int = 10,
                ):
        storage = optuna.storages.RDBStorage(url=db_path)
        study = optuna.load_study(study_name=study_name,
                                  storage=storage)
        df = study.trials_dataframe(
            attrs=("number", "state", "value", "datetime_start", "datetime_complete", "duration", "params"))

        # ==== 直接从 Optuna 数据库拉取并保存 Top-N ====
        try:
            # 过滤完成的 trial
            df_complete = df.copy()

            # 按目标方向选前N名
            if str(study.direction.name).upper() == "MAXIMIZE":
                top = df_complete.nlargest(read_lines_num, "value")
            else:
                raise NotImplementedError("目前仅支持最大化目标")

            # 另存成一个 Top-N 文件；避免与全量结果冲突
            Path(self.cfg.tuning.result_pth).mkdir(parents=True, exist_ok=True)
            top_path = f"{self.cfg.tuning.result_pth}/{self.cfg.read_db.task}_top{read_lines_num}_seed={self.cfg.module.RPPO.seed}_n_steps={self.cfg.read_db.trial_timesteps}_date={self.cfg.read_db.date}.csv"
            top.to_csv(top_path, index=False)

            # 基本验证
            assert Path(top_path).exists(), f"Top-N 写入失败：{top_path} 不存在"
            # 可选：再读一次并校验行数
            # check_top = pd.read_excel(top_path, engine="openpyxl")
            # assert len(check_top) <= read_lines_num, "Top-N 文件行数异常"

            logging.info(f"Top-N 最优结果已保存：{top_path}")
        except Exception as e:
            logging.error(f"保存 Top-N 失败：{e}")

    def check_db(self,
                 db_path: str = "sqlite:////mnt/sdb/home/dingweizu/zhuangzx/HAIGE_KF_Refactoring/results/RL_optuna/RPPO_trial_309475_20251108.db",
                 study_name: str = "ppo_recurrent_tuning_309475_20251108",
                 ):

        storage = db_path
        study = optuna.load_study(study_name=study_name, storage=storage)

        RUNG_STEP = int(self.cfg.read_db.trial_timesteps) // 5
        xs = []
        for t in study.get_trials(states=None):
            # 取该 trial 已上报的“最后一步”
            last = max(t.intermediate_values.keys()) if t.intermediate_values else None
            if last is not None and last >= RUNG_STEP:
                # 用“最后一次上报值”或你定义的指标
                xs.append(t.intermediate_values[last])

        print("到达或超过 rung 的 trial 数：", len(xs))
        if xs:
            xs = np.array(xs, float)
            # Hyperband/ASHA 的晋级阈值大致在 top 1/reduction_factor
            print("Top 1/3 分位阈值≈", np.quantile(xs, 2 / 3))


# endregion

def quick_check(cfg: DictConfig) -> None:
    gpu_id = cfg.gpu_id
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    logging.info(f'可见的GPU: {os.environ.get("CUDA_VISIBLE_DEVICES", "未设置")}')
    logging.info(f"使用的环境: {cfg.envmod} 整段测试/验证: {cfg.test_for_episode}")
    switch_values = list(cfg.switch.values())
    true_count = sum(1 for value in switch_values if value is True)
    # 3. 断言：确保只有一个开关是 True
    assert true_count == 1, (
        f"Switch 配置错误：必须有且只有一个模式为 'true'，"
        f"但现在有 {true_count} 个。请检查您的 'main.yaml' 文件下的 switch 配置。"
    )


@timing_minutes
@hydra.main(config_path='../../conf', config_name='config')
def main(cfg: DictConfig) -> None:
    """
    :param cfg:
    :return:
    """
    setup_logging()
    quick_check(cfg)
    seed_torch(cfg.seed)
    # --- Optuna integration (optional) ---
    if cfg.get('tuning') and cfg.tuning.get('enabled', False):
        logging.info("[Tuning] Starting...")
        tuner = General_Tuner(cfg)
        study = tuner.optuna_study()
        print("[Optuna] Best trial:")
        print("  number=", study.best_trial.number)
        print("  value=", study.best_trial.value)
        print("  params=", study.best_trial.params)
        return  # tuning 模式结束后直接返回，不走普通训练

    elif cfg.get('read_db') and cfg.read_db.get('enabled', False):
        logging.info("[Read_DB] Starting...")
        reader = General_Reader(cfg)
        reader.read_db(cfg.read_db.db_path, study_name=cfg.read_db.study_name,
                       read_lines_num=cfg.read_db.read_lines_num)
        reader.check_db()
        return  # read_db 模式结束后直接返回，不走普通训练

    elif cfg.get('train') and cfg.train.get('enabled', False):
        logging.info("[Train] Starting...")
        general_trainer = General_Trainer(cfg=cfg)
        general_trainer.training_env = general_trainer.gen_training_env(env_yaml=cfg.env.train_env)
        general_trainer.initialize_training_env()
        general_trainer.eval_env = general_trainer.gen_eval_env(env_yaml=cfg.env.eval_env)
        general_trainer.initialize_eval_env()
        general_trainer.model = general_trainer.gen_model()
        general_trainer.learn()
        return  # train 模式结束后直接返回

    elif cfg.get('test') and cfg.test.get('enabled', False):
        logging.info("[Test] Starting...")
        general_tester = General_Tester(cfg=cfg)
        results = {
            'Type': [],
            'rl_3D_err': [],
            'or_3D_err': [],
            'rl_ll_err': [],
            'or_ll_err': [],
            'rl_3D_err_RMSE': [],
            'or_3D_err_RMSE': [],
            'rl_ll_err_RMSE': [],
            'or_ll_err_RMSE': [],
        }
        general_tester.test_env = general_tester.gen_test_env(env_yaml=cfg.env.test_env)
        general_tester.model = general_tester.gen_model(Path(cfg.test.model_pth))
        general_tester.callback = general_tester.gen_callback()
        general_tester.collecting_features(results=results)
        general_tester.calc_results(results=results)
        df, err_reduction = general_tester.callback.calc_err_reduction(results, _type=cfg.result_type)
        general_tester.record_results(results=df)
        general_tester.on_test_end()
        logging.info(f'Test Finish! Results_{cfg.result_type}={round(err_reduction, 3)} are saved in {cfg.test_path}')
        return  # test 模式结束后直接返回

    elif cfg.get('transform') and cfg.transform.get('enabled', False):
        logging.info("[Transform] Starting...")
        general_transformer = General_Transformer(cfg=cfg)
        general_transformer.test_env = general_transformer.gen_test_env(env_yaml=cfg.env.test_env)
        general_transformer.model = general_transformer.gen_model(Path(cfg.transform.model_pth))
        general_transformer.transform()
        return
    else:
        raise ValueError("Invalid mode")


if __name__ == '__main__':
    if cfg_debug():
        main()
