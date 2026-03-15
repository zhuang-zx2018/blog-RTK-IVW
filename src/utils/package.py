# Author(s):    zhuan
# Date:         2025/9/4
# Time:         15:40

# Your code starts here
# Author(s):    zhuan
# Date:         2025/7/3
# Time:         15:26

# Your code starts here
__all__ = [
    'argparse',
    'os',
    'DummyVecEnv',
    'VecNormalize',
    'evaluate_policy',
    'EvalCallback',
    'CallbackList',
    'ProgressBarCallback',
    'deque',
    'get_latest_run_id',
    'Logger',
    'make_output_format',
    'th',
    'Path',
    'nn',
    'tp',
    'Any',
    'Union',
    'List',
    'Dict',
    'Type',
    'Tuple',
    'Iterable',
    'Optional',
    'cast',
    'logging',
    're',
    'scipy',
    'chi2',
    'distance',
    'gym',
    'spaces',
    'random',
    'pickle',
    'np',
    'pd',
    'importlib',
    'json',
    'yaml',
    'datetime',
    'timedelta',
    'dataclass',
    'field',
    'tqdm',
    'sys',
    'time',
    'deepcopy',
    'chain',
    'math',
    'radians',
    'cos',
    'sin',
    'asin',
    'sqrt',
    'RolloutBuffer',
    'BaseCallback',
    'OnPolicyAlgorithm',
    'BasePolicy',
    'GymEnv',
    'MaybeCallback',
    'Schedule',
    'explained_variance',
    'get_schedule_fn',
    'obs_as_tensor',
    'safe_mean',
    'VecEnv',
    'RecurrentDictRolloutBuffer',
    'RecurrentRolloutBuffer',
    'RecurrentActorCriticPolicy',
    'RNNStates',
    'CnnLstmPolicy',
    'MlpLstmPolicy',
    'MultiInputLstmPolicy',
    'sync_envs_normalization',
    'SubprocVecEnv',
    'Monitor',
    'Tensor',
    'autocast',
    'SummaryWriter',
    'load_from_zip_file',
    'recursive_getattr',
    'recursive_setattr',
    'save_to_zip_file',
    'io',
    'pathlib',
    'RecurrentMultiInputActorCriticPolicy',
    'BaseFeaturesExtractor',
    'CombinedExtractor',
    'MlpExtractor',
    'function',
    'GroupTaylorImportance',
    'haversine',
    'folium',
    'plt',
    'timezone',
    'hydra',
    'initialize',
    'compose',
    'OmegaConf',
    'DictConfig',
    'logging',
    'pm',
    'pmv',
    'wraps',
    'partial',
    'ThreadPoolExecutor',
    'Parallel',
    'delayed',
    'copy',
    'mp',
    'Manager',
    'threading',
    'queue',
    'optuna',
    'ColoredFormatter',
    'tf',
    'glob'
]

import argparse
import copy
import importlib
import io
import json
import logging
import logging
import multiprocessing as mp
import os
import pathlib
import pickle
import queue
import random
import re
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from datetime import timezone
from functools import wraps, partial
from glob import glob
from itertools import chain
from multiprocessing import Manager
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Type, Union, cast

import folium
import gym
import hydra
import math
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import pymap3d as pm
import pymap3d.vincenty as pmv
import scipy
import tensorflow as tf
import torch as th
import torch.nn as nn
import torch_pruning as tp
import yaml
from colorlog import ColoredFormatter
from gym import spaces
from haversine import haversine
from hydra import initialize, compose
from joblib import Parallel, delayed
from math import radians, cos, sin, asin, sqrt
from omegaconf import DictConfig, OmegaConf
from sb3_contrib.common.recurrent.buffers import RecurrentDictRolloutBuffer, RecurrentRolloutBuffer
from sb3_contrib.common.recurrent.policies import RecurrentActorCriticPolicy
from sb3_contrib.common.recurrent.policies import (
    RecurrentMultiInputActorCriticPolicy,
)
from sb3_contrib.common.recurrent.type_aliases import RNNStates
from sb3_contrib.ppo_recurrent.policies import CnnLstmPolicy, MlpLstmPolicy, MultiInputLstmPolicy
from scipy.spatial import distance
from scipy.stats import chi2
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.callbacks import CallbackList, ProgressBarCallback
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.logger import Logger, make_output_format
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.save_util import load_from_zip_file, recursive_getattr, recursive_setattr, \
    save_to_zip_file
from stable_baselines3.common.torch_layers import (
    BaseFeaturesExtractor,
    CombinedExtractor,
    MlpExtractor,
)
from stable_baselines3.common.type_aliases import GymEnv, MaybeCallback, Schedule
from stable_baselines3.common.utils import explained_variance, get_schedule_fn, obs_as_tensor, safe_mean
from stable_baselines3.common.utils import get_latest_run_id
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env import sync_envs_normalization, SubprocVecEnv
from torch import Tensor
from torch.amp import autocast
# --- 导入自定义PruningPolicy模块 ------------------------------------------------------------------------
from torch.utils.tensorboard import SummaryWriter
from torch_pruning.pruner import function
from torch_pruning.pruner.importance import GroupTaylorImportance
from tqdm import tqdm
