import os
import pickle
import re
from env.losfeature_funcs import LOSPRRprocess
import pandas as pd
from tqdm import tqdm
import numpy as np
# 导入封装好的模块
from gnss_processor import process_dat_to_df, auto_process_static_truth
from gnss_processor_cssr_long import process_rinex_to_df_cssr
# tqdm._instances.clear()
# --- 变量初始化保持不变 ---
truth_min_X, truth_min_Y, truth_min_Z = [], [], []
truth_max_X, truth_max_Y, truth_max_Z = [], [], []
rtk_min_X, rtk_min_Y, rtk_min_Z = [], [], []
rtk_max_X, rtk_max_Y, rtk_max_Z = [], [], []
truth_min_lat, truth_min_lon, truth_min_alt = [], [], []
truth_max_lat, truth_max_lon, truth_max_alt = [], [], []
rtk_min_lat, rtk_min_lon, rtk_min_alt = [], [], []
rtk_max_lat, rtk_max_lon, rtk_max_alt = [], [], []

# --- 基础配置 ---
dir_path = '/mnt/sdb/home/dingweizu/langlangfish/data_processing_lly/dataset/GDGS/'
# project_path = '/mnt/sdb/home/dingweizu/langlangfish/GDGS_project/processed_data'
project_path = '/mnt/sdb/home/dingweizu/langlangfish/GDGS_project/'
position_folders = ['CHY','DXC' ]

save_file = True
load_data = False

scenariolist = []
if load_data:
    with open(project_path + '/env/raw_df_pos_GDGS.pkl', "rb") as file:
        data_truth_dic = pickle.load(file)
    file.close()
    with open(project_path + '/env/processed_features_BDS_GDGS.pkl', "rb") as file:
        losfeature = pickle.load(file)
    file.close()
    satnum_df = pd.read_csv(f'{project_path}/env/raw_satnum_BDS_Haige_new.csv')
    traj_sum_df = pd.read_csv(f'{project_path}/env/raw_scenario_ID_GDGS.csv')
    sat_summary_multic_all = pd.read_csv(f'{project_path}/env/raw_satnum_BDS_Haige_new.csv')
    tripIDlist = traj_sum_df['tripID'].values.tolist()
else:
    gnss_dic = {}
    # with open(project_path + '/env/gnss_dic_BDS_GDGS.pkl', "rb") as file:
    #     gnss_dic = pickle.load(file)
    # file.close()
    data_truth_dic = {}
    los_feature = {}
    # with open(project_path + '/env/processed_features_BDS_GDGS.pkl', "rb") as file:
    #     los_feature = pickle.load(file)
    # file.close()
for pos in position_folders:
    current_pos_path = os.path.join(dir_path, pos)
    if not os.path.exists(current_pos_path):
        continue

    file_folders = [f for f in os.listdir(current_pos_path) if os.path.isdir(os.path.join(current_pos_path, f))]

    # 使用 tqdm 进度条
    pbar = tqdm(file_folders, desc=f"Processing {pos}", unit='scenario',position =0)

    for scenario in pbar:
        scenario_key = f"{pos}-{scenario}"
        path = os.path.join(current_pos_path, scenario)
        files = os.listdir(path)

        # 1. 第一步：获取 .dat 文件 (process_dat_to_df 内部已按之前建议增加自动编码和去重)
        dat_files = [os.path.join(path, f) for f in files if f.endswith('.dat')]
        if not dat_files:
            continue

        dat_path = dat_files[0]
        # 注意：请确保你 gnss_processor.py 里的 process_dat_to_df 已经按照刚才讨论的“自动编码+去重”逻辑修改过
        df_pos, L0 = process_dat_to_df(dat_path)

        # 使用 pbar.write 代替 print 避免破坏进度条
        pbar.write(f"[{scenario_key}] -> Detected Central Meridian: {L0}°E")

        # 2. 第二步：全自动解析真值文件
        truth_files = [os.path.join(path, f) for f in files if 'truth' in f]
        if not truth_files:
            continue
        truth_path = truth_files[0]
        gt_constants = auto_process_static_truth(truth_path, L0)
        true_rr_ecef = [gt_constants['gt_X_ecef'].iloc[0], gt_constants['gt_Y_ecef'].iloc[0],
                        gt_constants['gt_Z_ecef'].iloc[0]]

        # 3. 第三步：融合真值并计算偏差
        scenariolist.append(scenario_key)
        for col_name, val in gt_constants.items():
            df_pos[col_name] = val.iloc[0]
        data_truth_dic[scenario_key] = df_pos

        # 统计值记录 (使用 to_numpy() 保持效率)
        truth_min_X.append(np.min(df_pos['gt_X_ecef'].to_numpy()))
        truth_min_Y.append(np.min(df_pos['gt_Y_ecef'].to_numpy()))
        truth_min_Z.append(np.min(df_pos['gt_Z_ecef'].to_numpy()))
        truth_max_X.append(np.max(df_pos['gt_X_ecef'].to_numpy()))
        truth_max_Y.append(np.max(df_pos['gt_Y_ecef'].to_numpy()))
        truth_max_Z.append(np.max(df_pos['gt_Z_ecef'].to_numpy()))

        rtk_min_X.append(np.min(df_pos['X_ecef'].to_numpy()))
        rtk_min_Y.append(np.min(df_pos['Y_ecef'].to_numpy()))
        rtk_min_Z.append(np.min(df_pos['Z_ecef'].to_numpy()))
        rtk_max_X.append(np.max(df_pos['X_ecef'].to_numpy()))
        rtk_max_Y.append(np.max(df_pos['Y_ecef'].to_numpy()))
        rtk_max_Z.append(np.max(df_pos['Z_ecef'].to_numpy()))

        truth_min_lat.append(np.min(df_pos['gt_lat'].to_numpy()))
        truth_min_lon.append(np.min(df_pos['gt_lon'].to_numpy()))
        truth_min_alt.append(np.min(df_pos['gt_height'].to_numpy()))
        truth_max_lat.append(np.max(df_pos['gt_lat'].to_numpy()))
        truth_max_lon.append(np.max(df_pos['gt_lon'].to_numpy()))
        truth_max_alt.append(np.max(df_pos['gt_height'].to_numpy()))

        rtk_min_lat.append(np.min(df_pos['Latitude'].to_numpy()))
        rtk_min_lon.append(np.min(df_pos['Longitude'].to_numpy()))
        rtk_min_alt.append(np.min(df_pos['Height'].to_numpy()))
        rtk_max_lat.append(np.max(df_pos['Latitude'].to_numpy()))
        rtk_max_lon.append(np.max(df_pos['Longitude'].to_numpy()))
        rtk_max_alt.append(np.max(df_pos['Height'].to_numpy()))

        # 4. 第四步：处理卫星 OC 文件 (放宽后缀限制)
        # 匹配任意年份的 O 后缀，如 .26O, .80o, .23O
        obs_files = [f for f in files if re.search(r'\.\d{2}O$', f, re.IGNORECASE)]

        if obs_files:
        # if False:
            obs_name = obs_files[0]
            obs_path = os.path.join(path, obs_name)

            # 自动寻找对应的 C 文件 (不管是 .26C 还是 .80c)
            nav_ext = re.sub(r'[oO]$', lambda m: 'C' if m.group(0) == 'O' else 'c', obs_name[-3:])
            nav_name = obs_name[:-3] + nav_ext
            nav_path = os.path.join(path, nav_name)

            if os.path.exists(nav_path):
                gnss_dic[scenario_key] = process_rinex_to_df_cssr(obs_path, nav_path, true_rr_ecef,pbar = pbar)
                LOSPRR = LOSPRRprocess(gnss_dic[scenario_key], gt_constants, scenario, dir_path, df_pos)
                featureall, sat_summary_multic, interrupt_dic = LOSPRR.getitemECEF_rtkres(gnss_dic[scenario_key],
                                                                                          id_call=True)

                feature_steps = list(featureall.keys())
                df_pos = df_pos[df_pos['UTCtime'].isin(feature_steps)].reset_index(drop=True)
                los_feature[scenario_key] = featureall

                try:
                    sat_summary_multic_all.loc[:, scenario] = pd.DataFrame({scenario: sat_summary_multic['Nums']})
                except:
                    sat_summary_multic_all = sat_summary_multic.rename(columns={'Nums': scenario})
                pbar.write(f"   -> Satellite features aligned.")

# --- 保存文件 ---
if save_file:
    tripID_df = pd.DataFrame(scenariolist, columns=['tripID'])
    with open(project_path + '/processed_data/raw_df_pos_GDGS.pkl', 'wb') as f:
        pickle.dump(data_truth_dic, f, True)
    with open(project_path + '/processed_data/processed_features_BDS_GDGS.pkl', 'wb') as f:
        pickle.dump(los_feature, f, True)
    with open(project_path + '/processed_data/gnss_dic_BDS_GDGS.pkl', 'wb') as f:
        pickle.dump(gnss_dic, f, True)
    if 'sat_summary_multic_all' in locals():
        sat_summary_multic_all.to_csv(project_path + '/env/raw_satnum_BDS_GDGS.csv', index=True)
    tripID_df.to_csv(project_path + '/processed_data/raw_scenario_ID_GDGS.csv', index=True)

print("\n--- All Processing Finished ---")