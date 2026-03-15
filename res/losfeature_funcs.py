import sys, os
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from numpy.random import default_rng
import time

from gnss_lib.utils import datetime_to_tow
import gnss_lib.coordinates as coord
# from env.env_processing_gpsl1 import *

def no_repeat_num(input_str):
    x=[]
    x_pos=[]
    cnt=0
    for i in range(len(input_str)):
        if input_str[i] not in x:
            x.append(input_str[i])
            x_pos.append(cnt)
        cnt += 1
    x_pos.append(cnt)
    return len(x),x,x_pos[1:]

class LOSPRRprocess():
    def __init__ (self,gnss_df,truth_df,tripID,out_root,baseline_df):
        self._path=tripID
        self.gnss_df=gnss_df
        self.truth_df=truth_df
        self.out_root=out_root
        self.baseline_df=baseline_df

    def LOSPRRprocesses(self):
        _path=self._path
        gt=self.truth_df
        lla = gt[['LatitudeDegrees', 'LongitudeDegrees', 'AltitudeMeters']].to_numpy()
        ecef = coord.geodetic2ecef(lla)
        gt['ecefX'] = ecef[:, 0]
        gt['ecefY'] = ecef[:, 1]
        gt['ecefZ'] = ecef[:, 2]
        gt['b'] = np.zeros_like(ecef[:, 0])
        self.baseline_df['bias_bl'] = np.zeros_like(ecef[:, 0])
        self.baseline_df['bias_kf_igst'] = np.zeros_like(ecef[:, 0])

        data=self.gnss_df
        data["PrM"] = data["RawPseudorangeMeters"] \
                      + data["SvClockBiasMeters"] \
                      - data["IsrbMeters"] \
                      - data["IonosphericDelayMeters"] \
                      - data["TroposphericDelayMeters"]
        data["SvName"] = data["SignalType"] + "_" + str(data["Svid"])
        data["SvName"] = data["ConstellationType"].replace(
            [1, 3, 4, 5, 6], ["G", "R", "Q", "B", "E"]) \
                         + data["Svid"].astype(str)
        derived_timestamps = data['utcTimeMillis'].unique()
        gt_timestamps = gt['UnixTimeMillis'].unique()
        gt["millisSinceGpsEpoch"]=gt['UnixTimeMillis']

        # The timestamps in derived are one epoch ahead. We need to map each epoch
        # in derived to the prior one (in Raw).
        indexes = np.searchsorted(gt_timestamps, derived_timestamps)
        # from_t_to_fix_derived = dict(zip(derived_timestamps, gt_timestamps[indexes - 1])) # -1 because GSDC2021 mismatch
        from_t_to_fix_derived = dict(zip(derived_timestamps, gt_timestamps[indexes]))
        data['millisSinceGpsEpoch_old'] = data['utcTimeMillis'].values
        data['millisSinceGpsEpoch'] = np.array(
            list(map(lambda v: from_t_to_fix_derived[v], data['utcTimeMillis'])))

        count = 0
        chunk = []
        chunk_num = 0
        null_break=False
        min_sat_all=1e6
        max_sat_all=0
        min_sat_gpsl1=1e6
        max_sat_gpsl1=0
        min_sat_glog1=1e6
        max_sat_glog1=0
        min_sat_bdsb1i=1e6
        max_sat_bdsb1i=0
        min_sat_gale1=1e6
        max_sat_gale1=0
        min_sat_gpsl5=1e6
        max_sat_gpsl5=0
        min_sat_gale5a=1e6
        max_sat_gale5a=0
        min_sat_qzsj1=1e6
        max_sat_qzsj1=0
        min_sat_qzsj5=1e6
        max_sat_qzsj5=0

        for idx, dframe in data.groupby("millisSinceGpsEpoch"):
            # Drop duplicate data if it exists
            dframe.drop_duplicates(inplace=True)
            # remove nans in dframe 20221025
            dframe = dframe[dframe['SignalType'].notna()]
            # Remove all signals except GPS L1
            dframe_L1 = dframe.drop(index=dframe.loc[dframe["SignalType"] != "GPS_L1"].index)
            dframe_L1.drop_duplicates(subset=['Svid'], inplace=True)
            dframe_L1.reset_index(drop=True, inplace=True)
            # remove  QZS_J1 and  QZS_J5
            dframe_multic = dframe.drop(index=dframe.loc[dframe["SignalType"] == "QZS_J1"].index)
            dframe_multic = dframe_multic.drop(index=dframe.loc[dframe["SignalType"] == "QZS_J5"].index)
            #  Svid rules
            #  GPS_L1 +0 , GPS_L5 +100
            #  BDS_B1I +200
            #  GLO_G1 +300
            #  GAL_E1 +400, GAL_E5A +500
            dframe_multic.loc[dframe["SignalType"] == "GPS_L5", 'Svid']+=100
            dframe_multic.loc[dframe["SignalType"] == "BDS_B1I", 'Svid']+=200
            dframe_multic.loc[dframe["SignalType"] == "GLO_G1", 'Svid']+=300
            dframe_multic.loc[dframe["SignalType"] == "GAL_E1", 'Svid']+=400
            dframe_multic.loc[dframe["SignalType"] == "GAL_E5A", 'Svid']+=500
            dframe_multic.drop_duplicates(subset=['Svid'], inplace=True)
            dframe_multic.reset_index(drop=True, inplace=True)
            # Use satellite measurements to obtain receiver clock ground truth estimate
            gt_row = gt["millisSinceGpsEpoch"] == idx
            gt_slice = gt.loc[gt_row].copy()
            bl_row = self.baseline_df['UnixTimeMillis']==idx
            baseline_slice=self.baseline_df.loc[bl_row].copy()

            # record sat nums
            if len(dframe)>max_sat_all:
                max_sat_all=len(dframe)
            if len(dframe)<min_sat_all:
                min_sat_all=len(dframe)
            if len(dframe_L1)>max_sat_gpsl1:
                max_sat_gpsl1=len(dframe_L1)
            if len(dframe_L1)<min_sat_gpsl1:
                min_sat_gpsl1=len(dframe_L1)
            tmpnum=len(dframe.drop(index=dframe.loc[dframe["SignalType"] != "GLO_G1"].index))
            if tmpnum>max_sat_glog1:
                max_sat_glog1=tmpnum
            if tmpnum<min_sat_glog1:
                min_sat_glog1=tmpnum
            tmpnum=len(dframe.drop(index=dframe.loc[dframe["SignalType"] != "BDS_B1I"].index))
            if tmpnum>max_sat_bdsb1i:
                max_sat_bdsb1i=tmpnum
            if tmpnum<min_sat_bdsb1i:
                min_sat_bdsb1i=tmpnum
            tmpnum=len(dframe.drop(index=dframe.loc[dframe["SignalType"] != "GAL_E1"].index))
            if tmpnum>max_sat_gale1:
                max_sat_gale1=tmpnum
            if tmpnum<min_sat_gale1:
                min_sat_gale1=tmpnum
            tmpnum=len(dframe.drop(index=dframe.loc[dframe["SignalType"] != "GPS_L5"].index))
            if tmpnum>max_sat_gpsl5:
                max_sat_gpsl5=tmpnum
            if tmpnum<min_sat_gpsl5:
                min_sat_gpsl5=tmpnum
            tmpnum=len(dframe.drop(index=dframe.loc[dframe["SignalType"] != "GAL_E5A"].index))
            if tmpnum>max_sat_gale5a:
                max_sat_gale5a=tmpnum
            if tmpnum<min_sat_gale5a:
                min_sat_gale5a=tmpnum
            tmpnum=len(dframe.drop(index=dframe.loc[dframe["SignalType"] != "QZS_J1"].index))
            if tmpnum>max_sat_qzsj1:
                max_sat_qzsj1=tmpnum
            if tmpnum<min_sat_qzsj1:
                min_sat_qzsj1=tmpnum
            tmpnum=len(dframe.drop(index=dframe.loc[dframe["SignalType"] != "QZS_J5"].index))
            if tmpnum>max_sat_qzsj5:
                max_sat_qzsj5=tmpnum
            if tmpnum<min_sat_qzsj5:
                min_sat_qzsj5=tmpnum
            # if (idx>=1619481583000 and idx <=1619481600000) or (chunk_num>=130):
            #     checknow=1
            # In case gt_slice is empty, find closest ground truth
            if len(gt_slice) == 0:
                low_gt_half = gt.loc[gt['UnixTimeMillis'] <= idx]
                try:
                    low_diff = np.abs(low_gt_half.iloc[-1]['millisSinceGpsEpoch'] - idx)
                except IndexError:
                    low_diff = 10000
                high_gt_half = gt.loc[gt['millisSinceGpsEpoch'] >= idx]
                try:
                    high_diff = np.abs(high_gt_half.iloc[0]['millisSinceGpsEpoch'] - idx)
                except IndexError:
                    high_diff = 10000
                if low_diff < high_diff:
                    gt_slice = low_gt_half.iloc[[-1]]
                else:
                    gt_slice = high_gt_half.iloc[[0]]
            # gt_slice['b'] = solve_gt_b(dframe, gt_slice)
            gt_slice['b'] = solve_gt_b_GSDC2022(dframe, gt_slice)
            gt.loc[gt_row, 'b'] = gt_slice['b']
            gt_slice['Wls_bias']=solve_wls_b_GSDC2022(dframe, gt_slice)
            self.baseline_df.loc[bl_row, 'bias_bl']=gt_slice['Wls_bias']
            # if len(dframe_L1)>0:
            #     gt_slice['Wls_bias']=solve_wls_b_GSDC2022(dframe_L1, gt_slice)
            # else:
            #     gt_slice['Wls_bias'] = 0.0
            if len(baseline_slice)>0:
                baseline_slice['bias_kf_igst']=solve_kf_b_GSDC2022(dframe, baseline_slice)
                self.baseline_df.loc[bl_row, 'bias_kf_igst']=baseline_slice['bias_kf_igst']
            else:
                bugt=1

            # Add ground truth to the measurement data frame
            shaped_ones = np.ones(len(dframe_multic))
            # .to_numpy() required because gt_slice is always a DataFrame (ensures receiver bias value is always a scalar)
            dframe_multic.loc[:, 'ecefX'] = gt_slice['ecefX'].to_numpy() * shaped_ones
            dframe_multic.loc[:, 'ecefY'] = gt_slice['ecefY'].to_numpy() * shaped_ones
            dframe_multic.loc[:, 'ecefZ'] = gt_slice['ecefZ'].to_numpy() * shaped_ones
            dframe_multic.loc[:, 'b'] = gt_slice['b'].to_numpy() * shaped_ones
            dframe_multic.loc[:, 'Wls_bias'] = gt_slice['Wls_bias'].to_numpy() * shaped_ones
            dframe_multic.loc[:, 'XEcefMeters_kf_igst'] = baseline_slice['XEcefMeters_kf_igst'].to_numpy() * shaped_ones
            dframe_multic.loc[:, 'YEcefMeters_kf_igst'] = baseline_slice['YEcefMeters_kf_igst'].to_numpy() * shaped_ones
            dframe_multic.loc[:, 'ZEcefMeters_kf_igst'] = baseline_slice['ZEcefMeters_kf_igst'].to_numpy() * shaped_ones
            ecefxyz_kf_igst = baseline_slice[['XEcefMeters_kf_igst', 'YEcefMeters_kf_igst', 'ZEcefMeters_kf_igst']].to_numpy()
            lla_kf_igst = coord.ecef2geodetic(ecefxyz_kf_igst).reshape(-1)
            dframe_multic.loc[:, 'LatitudeDegrees_kf_igst'] = lla_kf_igst[0] * shaped_ones
            dframe_multic.loc[:, 'LongitudeDegrees_kf_igst'] = lla_kf_igst[1] * shaped_ones
            dframe_multic.loc[:, 'AltitudeMeters_kf_igst'] = lla_kf_igst[2] * shaped_ones
            dframe_multic.loc[:, 'bias_kf_igst'] = baseline_slice['bias_kf_igst'].to_numpy() * shaped_ones
            if dframe_multic.isnull().values.any():
                nan_record=pd.DataFrame({'col':dframe_multic.isnull().any()})
                nan_names=nan_record[nan_record.col==True].index.to_list()
                if 'ecefX' in nan_names or 'b' in nan_names or 'Wls_bias' in nan_names:
                    print(dframe_multic)
                    filer=open(self.out_root + '/env/nan_records_multic.txt','a+')
                    print(f'NaNs in DF columns {nan_names} at one epoch, sat num {len(dframe)}')
                    filer.write(f'{_path} NaNs in DF columns {nan_names} at one epoch, sat num {len(dframe)}, visible sat num {len(dframe_multic)}\n')
                    filer.close()
                    null_break=True
                    break
                    # raise ValueError('NaNs in DF at one epoch')
            chunk.append(dframe_multic)
            count += 1

        # recording sat nums
        filer = open(self.out_root + '/env/sat_num_records_multic.txt', 'a+')
        filer.write(f'{_path}, satnum, {min_sat_all}, {max_sat_all}, GPS_L1, {min_sat_gpsl1}, {max_sat_gpsl1}, '
                    f'GLO_G1, {min_sat_glog1}, {max_sat_glog1}, BDS_B1I, {min_sat_bdsb1i}, {max_sat_bdsb1i}, '
                    f'GAL_E1, {min_sat_gale1}, {max_sat_gale1}, GPS_L5, {min_sat_gpsl5}, {max_sat_gpsl5}, '
                    f'GAL_E5A, {min_sat_gale5a}, {max_sat_gale5a}, QZS_J1, {min_sat_qzsj1}, {max_sat_qzsj1}, '
                    f'QZS_J5, {min_sat_qzsj5}, {max_sat_qzsj5}\n')
        filer.close()
        chunk_df = pd.concat(chunk)
        return chunk_df

    def getitemECEF(self, idx, biastrig, gnss_df, id_call):#, guess_XYZb=None
        # record sat num of all constellation, total sat num 53, in summary
        satnum=50
        gpsl1satnum=33
        #  GPS_1C, G** +0 , GPS_5Q +100
        #  BDS_2I, C** +200 BDS_5Q +600
        #  GLO_G1, R**   +300
        #  GAL_1C, E** +400, GAL_5Q +500
        #  QZSS_1C, J** +700, QZSS_5Q +800
        cons_name=['GPS_1C', 'GPS_5Q', 'GAL_1C', 'GAL_5Q', 'QZSS_1C', 'QZSS_5Q']
        bds_name=['BDS_2I', 'BDS_5Q'] #'BDS','GLO',
        satname_b=[f'{bds_name[j]}_s{i}' for j in range(len(bds_name)) for i in range(1,70+1) ]
        satname=[f'{cons_name[j]}_s{i}' for j in range(len(cons_name)) for i in range(1,satnum+1) ]
        satname=satname_b+satname
        sat_summary_multic=pd.DataFrame({'Svid':satname,
                                        'Nums':np.zeros(len(satname))})
        pd_tmp=pd.DataFrame({'Svid':['Prrmax','Prrmin','LosXmax','LosXmin',
                                     'LosYmax','LosYmin','LosZmax','LosZmin',
                                     'Prrmean','Prrstd','LosXmean','LosXstd',
                                     'LosYmean','LosYstd','LosZmean','LosZstd',
                                     'Prrabsmean','Prrabsstd','LosXabsmean','LosXabsstd',
                                     'LosYabsmean','LosYabsstd','LosZabsmean','LosZabsstd',
                                     'Edgenummean','Edgenumstd','Edgenummax','Edgenummin','SatsigalSum','SatsigalMean','SatsigalMax','SatsigalMin',
                                     'SatNumMean','SatNumStd','SatNumMax','SatNumMin',
                                     'GPS_1CNumMean','GPS_1CNumStd','GPS_1CNumMax','GPS_1CNumMin','GPS_5QNumMean','GPS_5QNumStd','GPS_5QNumMax','GPS_5QNumMin',
                                     'BDS_2INumMean','BDS_2INumStd','BDS_2INumMax','BDS_2INumMin','BDS_5QNumMean','BDS_5QNumStd','BDS_5QNumMax','BDS_5QNumMin',
                                     'GAL_1CNumMean','GAL_1CNumStd','GAL_1CNumMax','GAL_1CNumMin','GAL_5QNumMean','GAL_5QNumStd','GAL_5QNumMax','GAL_5QNumMin',
                                     'QZSS_1CNumMean','QZSS_1CNumStd','QZSS_1CNumMax','QZSS_1CNumMin','QZSS_5QNumMean','QZSS_5QNumStd','QZSS_5QNumMax','QZSS_5QNumMin',],
                                        'Nums':[-1e4,1e4,-1e4,1e4,-1e4,1e4,-1e4,1e4,
                                                -1e4,1e4,-1e4,1e4,-1e4,1e4,-1e4,1e4,
                                                0,0,0,0,0,0,0,0,0,0,0,0,
                                                0,0,0,0,0,0,0,0,
                                                0,0,0,0,0,0,0,0,
                                                0,0,0,0,0,0,0,0,
                                                0,0,0,0,0,0,0,0,
                                                0,0,0,0,0,0,0,0,]})
        #'GPS_1C':0 , 'GPS_5Q':0, 'BDS_2I':0, 'BDS_5Q':0, 'GAL_1C':0, 'GAL_5Q':0,'QZSS_1C':0, 'QZSS_5Q'
        sat_summary_multic=sat_summary_multic.append(pd_tmp, ignore_index = True)

        # key, timestep = self.indices[idx]
        # key_file, times = self.get_files(key)
        gnss_df['UnixTimeMillis_ref']=gnss_df['UnixTimeMillis_ref'].astype(int)
        self.truth_df['UnixTimeMillis_ref']=self.truth_df['UnixTimeMillis_ref'].astype(int)
        self.baseline_df['UnixTimeMillis_ref']=self.baseline_df['UnixTimeMillis_ref'].astype(int)
        # match unprocess gnss
        time_Finindex=self.baseline_df[self.baseline_df['UnixTimeMillis_ref']<=max(gnss_df['UnixTimeMillis_ref'])].index.tolist()
        times=self.baseline_df.loc[:time_Finindex[-1],'UnixTimeMillis_ref'].to_numpy()
        baseline_llh=np.array([self.baseline_df['latitude(deg)'], self.baseline_df['longitude(deg)'],
                                  self.baseline_df['height(m)']]).T
        baseline_xyz=coord.geodetic2ecef(baseline_llh)
        self.baseline_df['XEcefMeters']=baseline_xyz[:,0]
        self.baseline_df['YEcefMeters']=baseline_xyz[:,1]
        self.baseline_df['ZEcefMeters']=baseline_xyz[:,2]
        featureall={}
        featureonlyall=[]
        edgenumall=[]
        satsummaryall=[]
        timecnt=0
        timecnt_v=0
        timecnt_internal=1e3
        for timestep in times:
            try:
                data = gnss_df[gnss_df['UnixTimeMillis_ref'] == timestep]
                data_truth=self.truth_df[self.truth_df['UnixTimeMillis_ref'] == timestep]
                data_baseline=self.baseline_df[self.baseline_df['UnixTimeMillis_ref'] == timestep]
            except:
                raise ValueError('idx not found in dataset')
            # _data0 = data.iloc[0]

            satsig_num=len(data)
            # debug
            timecnt+=1
            if timecnt>timecnt_v:
                t=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                print(f'{timestep}, {satsig_num},{t}')
                timecnt_v+=timecnt_internal
            #  GPS_1C, G** +0 , GPS_5Q +100
            #  BDS_2I, C** +200 BDS_5Q +600
            #  GLO_G1, R**   +300
            #  GAL_1C, E** +400, GAL_5Q +500
            #  QZSS_1C, J** +700, QZSS_5Q +800
            sat_ids=[]
            sat_numids=[]
            signum={'GPS_1C':0 , 'GPS_5Q':0, 'BDS_2I':0, 'BDS_5Q':0, 'GAL_1C':0, 'GAL_5Q':0,
                    'QZSS_1C':0, 'QZSS_5Q':0}
            signum=pd.DataFrame([signum])
            rownames = data.index
            for id in rownames:
                SignalType=data.loc[id,'SignalType']
                signum[SignalType]+=1
                Svid=data.loc[id,'Svid']
                sat_ids.append(f'{SignalType[:4]}{Svid}')
                sat_summary_multic.loc[sat_summary_multic['Svid'] == f'{SignalType}_s{Svid}', 'Nums'] += 1
                if SignalType=='GPS_1C':
                    sat_numids.append(Svid)
                elif SignalType=='GPS_5Q':
                    sat_numids.append(Svid+100)
                elif SignalType=='BDS_2I':
                    sat_numids.append(Svid+200)
                elif SignalType=='BDS_5Q':
                    sat_numids.append(Svid+600)
                elif SignalType=='GAL_1C':
                    sat_numids.append(Svid+400)
                elif SignalType=='GAL_5Q':
                    sat_numids.append(Svid+500)
                elif SignalType=='QZSS_1C':
                    sat_numids.append(Svid+700)
                elif SignalType=='QZSS_5Q':
                    sat_numids.append(Svid+800)
            sat_num,satnames,satnamepos=no_repeat_num(sat_ids)
            satsummary=[sat_num,satsig_num]+list(signum.loc[0,:])
            satsummaryall.append(np.array(satsummary).reshape(1,len(satsummary)))

            # Select random initialization
            true_XYZb = np.array([data_truth['ecefX'], data_truth['ecefY'], data_truth['ecefZ']])
            guess_XYZb= np.array([data_baseline['XEcefMeters'], data_baseline['YEcefMeters'],
                                  data_baseline['ZEcefMeters']])

            # Primary feature extraction
            expected_pseudo, satXYZV = expected_measurements_TD(data, guess_XYZb)

            residuals = (data['PseudorangeMeters'] - expected_pseudo).to_numpy()
            los_vector = (satXYZV[['x', 'y', 'z']] - guess_XYZb.T[:3])
            los_vector = los_vector.div(np.sqrt(np.square(los_vector).sum(axis=1)), axis='rows').to_numpy()
            # los_vector = ref_local.ecef2nedv(los_vector)

            features = np.concatenate((np.reshape(residuals, [-1, 1]), los_vector), axis=1)
            featureonlyall.append(features)
            if id_call:
                features=np.insert(features, 0, values=sat_numids, axis=1)

            #multi c edge_thre=5
            edge_thre = 5
            max_visible_sat = 53
            values=torch.tensor(features[:,0]) #
            diffs = np.abs(values[:, None] - values[None, :])
            diagvalues=torch.diag_embed(torch.tensor(np.ones([diffs.shape[0],])*100))
            diffs = diffs+diagvalues
            edge_index = torch.nonzero(diffs <= edge_thre, as_tuple=False).t()
            values_id=features[:,0]
            edges = []
            n=len(values_id)
            for i in range(n):
                tmp=values_id.copy()
                tmp[i]=1e4
                for j in range(n):
                    if values_id[i] < 100 and tmp[j] < 100:
                        edges.append([i, j])
                        edges.append([j, i])
                    elif 100< values_id[i] < 200 and 100< tmp[j] < 200:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 200< values_id[i] < 300 and 200< tmp[j] < 300:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 300< values_id[i] < 400 and 300< tmp[j] < 400:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 400< values_id[i] < 500 and 400< tmp[j] < 500:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 500< values_id[i] < 600 and 500< tmp[j] < 600:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 600< values_id[i] < 700 and 600< tmp[j] < 700:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 700< values_id[i] < 800 and 700< tmp[j] < 800:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 800< values_id[i] < 900 and 800< tmp[j] < 900:
                        edges.append((i, j))
                        edges.append((j, i))
            edge_index_cons = np.array(edges).T
            try:
                edge_index_all = np.concatenate((edge_index,edge_index_cons),axis=1)
            except:
                print('edge_index')
                print(edge_index)
                print('edge_index_cons')
                print(edge_index_cons)
            edge_index_unique = np.unique(edge_index_all, axis=1, return_index=True)
            edge_index_m = edge_index_unique[0]
            edgenumall.append(edge_index_m.shape[-1])

            # edge_size=edge_index_m.shape[-1]
            # edge_index_shape = np.zeros([2, max_visible_sat*(max_visible_sat-1)])
            # edge_index_shape[:,:(edge_size)] = edge_index_m

            sample = {
                'features': features, #torch.Tensor(features)
                'true_correction': (true_XYZb - guess_XYZb)[:3],
                'guess': guess_XYZb,
                'edge_index': edge_index_m
            }
            featureall[timestep]=sample

        # if self.transform is not None:
        #     sample = self.transform(sample)
        # record
        featureonlyall=np.concatenate(featureonlyall)
        satsummaryall=np.concatenate(satsummaryall,0)
        edgenumall=np.array(edgenumall)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrmax', 'Nums']=max(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrmin', 'Nums']=min(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXmax', 'Nums']=max(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXmin', 'Nums']=min(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYmax', 'Nums']=max(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYmin', 'Nums']=min(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZmax', 'Nums']=max(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZmin', 'Nums']=min(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrmean', 'Nums']=np.mean(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrstd', 'Nums']=np.std(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXmean', 'Nums']=np.mean(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXstd', 'Nums']=np.std(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYmean', 'Nums']=np.mean(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYstd', 'Nums']=np.std(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZmean', 'Nums']=np.mean(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZstd', 'Nums']=np.std(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrabsmean', 'Nums']=np.mean(np.abs(featureonlyall[:,0]))
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrabsstd', 'Nums']=np.std(np.abs(featureonlyall[:,0]))
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXabsmean', 'Nums']=np.mean(np.abs(featureonlyall[:,1]))
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXabsstd', 'Nums']=np.std(np.abs(featureonlyall[:,1]))
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYabsmean', 'Nums']=np.mean(np.abs(featureonlyall[:,2]))
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYabsstd', 'Nums']=np.std(np.abs(featureonlyall[:,2]))
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZabsmean', 'Nums']=np.mean(np.abs(featureonlyall[:,3]))
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZabsstd', 'Nums']=np.std(np.abs(featureonlyall[:,3]))
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Edgenummean', 'Nums']=np.mean(edgenumall)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Edgenumstd', 'Nums']=np.std(edgenumall)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Edgenummax', 'Nums']=max(edgenumall)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Edgenummin', 'Nums']=min(edgenumall)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalSum', 'Nums']=np.sum(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalMean', 'Nums']=np.mean(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalMax', 'Nums']=np.max(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalMean', 'Nums']=np.min(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumMean', 'Nums']=np.mean(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumStd', 'Nums']=np.std(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumMax', 'Nums']=np.max(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumMin', 'Nums']=np.min(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_1CNumMean', 'Nums']=np.mean(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_1CNumStd', 'Nums']=np.std(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_1CNumMax', 'Nums']=np.max(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_1CNumMin', 'Nums']=np.min(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_5QNumMean', 'Nums']=np.mean(satsummaryall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_5QNumStd', 'Nums']=np.std(satsummaryall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_5QNumMax', 'Nums']=np.max(satsummaryall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_5QNumMin', 'Nums']=np.min(satsummaryall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_2INumMean', 'Nums']=np.mean(satsummaryall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_2INumStd', 'Nums']=np.std(satsummaryall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_2INumMax', 'Nums']=np.max(satsummaryall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_2INumMin', 'Nums']=np.min(satsummaryall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_5QNumMean', 'Nums']=np.mean(satsummaryall[:,5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_5QNumStd', 'Nums']=np.std(satsummaryall[:,5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_5QNumMax', 'Nums']=np.max(satsummaryall[:,5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_5QNumMin', 'Nums']=np.min(satsummaryall[:,5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_1CNumMean', 'Nums']=np.mean(satsummaryall[:,6])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_1CNumStd', 'Nums']=np.std(satsummaryall[:,6])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_1CNumMax', 'Nums']=np.max(satsummaryall[:,6])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_1CNumMin', 'Nums']=np.min(satsummaryall[:,6])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_5QNumMean', 'Nums']=np.mean(satsummaryall[:,7])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_5QNumStd', 'Nums']=np.std(satsummaryall[:,7])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_5QNumMax', 'Nums']=np.max(satsummaryall[:,7])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_5QNumMin', 'Nums']=np.min(satsummaryall[:,7])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_1CNumMean', 'Nums']=np.mean(satsummaryall[:,8])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_1CNumStd', 'Nums']=np.std(satsummaryall[:,8])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_1CNumMax', 'Nums']=np.max(satsummaryall[:,8])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_1CNumMin', 'Nums']=np.min(satsummaryall[:,8])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_5QNumMean', 'Nums']=np.mean(satsummaryall[:,9])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_5QNumStd', 'Nums']=np.std(satsummaryall[:,9])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_5QNumMax', 'Nums']=np.max(satsummaryall[:,9])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_5QNumMin', 'Nums']=np.min(satsummaryall[:,9])

        t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        print(f'Traj finished. {timestep}, {timecnt}, {np.sum(satsummaryall[:,0])}, {t}')
        # 'SatsigalSum', 'SatsigalMean', 'SatsigalMax', 'SatsigalMin',
        # 'SatNumMean', 'SatNumStd', 'SatNumMax', 'SatNumMin'
        # 'GPS_1C':0 , 'GPS_5Q':0, 'BDS_2I':0, 'BDS_5Q':0, 'GAL_1C':0, 'GAL_5Q':0,'QZSS_1C':0, 'QZSS_5Q'
        return featureall, sat_summary_multic

    def getitemECEF_statres(self, idx, biastrig, gnss_df, id_call):#, guess_XYZb=None
        # record sat num of all constellation, total sat num 53, in summary
        satnum=50
        gpsl1satnum=33
        #  GPS, G** +0 , GPS_5Q +100
        #  BDS, C** +200 BDS_5Q +600
        #  GLO_G1, R**   +300
        #  GAL, E** +400, GAL_5Q +500
        #  QZSS, J** +700, QZSS_5Q +800
        cons_name=['G', 'E', 'J']
        bds_name=['C'] #'BDS','GLO',
        satnum_dic={'C':60, 'G':40, 'E':40, 'J':10}
        satname_b=[f'{bds_name[j]}{i:02}' for j in range(len(bds_name)) for i in range(1,satnum_dic[bds_name[j]]+1) ]
        satname=[f'{cons_name[j]}{i:02}' for j in range(len(cons_name)) for i in range(1,satnum_dic[cons_name[j]]+1) ]
        satname=satname_b+satname
        sat_summary_multic=pd.DataFrame({'Svid':satname,
                                        'Nums':np.zeros(len(satname))})
        pd_tmp=pd.DataFrame({'Svid':['Prrmax','Prrmin','LosXmax','LosXmin',
                                     'LosYmax','LosYmin','LosZmax','LosZmin',
                                     'Prrmean','Prrstd','LosXmean','LosXstd',
                                     'LosYmean','LosYstd','LosZmean','LosZstd',
                                     'Edgenummean','Edgenumstd','Edgenummax','Edgenummin','SatsigalSum','SatsigalMean','SatsigalMax','SatsigalMin',
                                     'SatNumSum','SatNumMean','SatNumMax','SatNumMin',
                                     'GPS_NumMean','GPS_NumStd','GPS_NumMax','GPS_NumMin',
                                     'BDS_NumMean','BDS_NumStd','BDS_NumMax','BDS_NumMin',
                                     'GAL_NumMean','GAL_NumStd','GAL_NumMax','GAL_NumMin',
                                     'QZSS_NumMean','QZSS_NumStd','QZSS_NumMax','QZSS_NumMin',],
                                        'Nums':[-1e4,1e4,-1e4,1e4,-1e4,1e4,-1e4,1e4,
                                                -1e4,1e4,-1e4,1e4,-1e4,1e4,-1e4,1e4,
                                                0,0,0,0,0,0,0,0,0,0,0,0,
                                                0,0,0,0,0,0,0,0,
                                                0,0,0,0,0,0,0,0,]})
        #'GPS_1C':0 , 'GPS_5Q':0, 'BDS_2I':0, 'BDS_5Q':0, 'GAL_1C':0, 'GAL_5Q':0,'QZSS_1C':0, 'QZSS_5Q'
        sat_summary_multic=sat_summary_multic.append(pd_tmp, ignore_index = True)

        # key, timestep = self.indices[idx]
        # key_file, times = self.get_files(key)
        gnss_df['UnixTimeMillis_ref']=gnss_df['UnixTimeMillis_ref'].astype(int)
        self.truth_df['UnixTimeMillis_ref']=self.truth_df['UnixTimeMillis_ref'].astype(int)
        self.baseline_df['UnixTimeMillis_ref']=self.baseline_df['UnixTimeMillis_ref'].astype(int)
        # match unprocess gnss
        time_Finindex=self.baseline_df[self.baseline_df['UnixTimeMillis_ref']<=max(gnss_df['UnixTimeMillis_ref'])].index.tolist()
        times=self.baseline_df.loc[:time_Finindex[-1],'UnixTimeMillis_ref'].to_numpy()
        baseline_llh=np.array([self.baseline_df['latitude(deg)'], self.baseline_df['longitude(deg)'],
                                  self.baseline_df['height(m)']]).T
        baseline_xyz=coord.geodetic2ecef(baseline_llh)
        self.baseline_df['XEcefMeters']=baseline_xyz[:,0]
        self.baseline_df['YEcefMeters']=baseline_xyz[:,1]
        self.baseline_df['ZEcefMeters']=baseline_xyz[:,2]
        featureall={}
        featureonlyall=[]
        edgenumall=[]
        satsummaryall=[]
        timecnt=0
        timecnt_v=0
        timecnt_internal=1e3
        for timestep in times:
            try:
                data = gnss_df[gnss_df['UnixTimeMillis_ref'] == timestep]
                data_truth=self.truth_df[self.truth_df['UnixTimeMillis_ref'] == timestep]
                data_baseline=self.baseline_df[self.baseline_df['UnixTimeMillis_ref'] == timestep]
            except:
                raise ValueError('idx not found in dataset')

            satsig_num=len(data)
            # debug
            timecnt+=1
            if timecnt>timecnt_v:
                t=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                print(f'{timestep}, {satsig_num},{t}')
                timecnt_v+=timecnt_internal
            #  GPS, G** +0 , GPS_5Q +100
            #  BDS, C** +200 BDS_5Q +600
            #  GLO_G1, R**   +300
            #  GAL, E** +400, GAL_5Q +500
            #  QZSS, J** +700, QZSS_5Q +800
            sat_ids=[]
            sat_numids=[]
            signum={'GPS':0, 'BDS':0, 'GAL':0,
                    'QZSS':0}
            signum=pd.DataFrame([signum])
            rownames = data.index
            for id in rownames:
                SignalType=data.loc[id,'satID'][0]
                Svid=int(data.loc[id,'satID'][1:])
                sat_ids.append(data.loc[id,'satID'])
                sat_summary_multic.loc[sat_summary_multic['Svid'] == data.loc[id,'satID'], 'Nums'] += 1
                if SignalType=='G':
                    sat_numids.append(Svid)
                    signum['GPS'] += 1
                elif SignalType=='C':
                    sat_numids.append(Svid+200)
                    signum['BDS'] += 1
                elif SignalType=='E':
                    sat_numids.append(Svid+400)
                    signum['GAL'] += 1
                elif SignalType=='J':
                    sat_numids.append(Svid+700)
                    signum['QZSS'] += 1
            sat_num,satnames,satnamepos=no_repeat_num(sat_ids)
            satsummary=[sat_num,satsig_num]+list(signum.loc[0,:])
            satsummaryall.append(np.array(satsummary).reshape(1,len(satsummary)))

            # Select random initialization
            true_XYZb = np.array([data_truth['ecefX'], data_truth['ecefY'], data_truth['ecefZ']])
            guess_XYZb= np.array([data_baseline['XEcefMeters'], data_baseline['YEcefMeters'],
                                  data_baseline['ZEcefMeters']])

            # Primary feature extraction
            expected_pseudo, satXYZV = expected_measurements_TD(data, guess_XYZb)
            # residuals = (data['PseudorangeMeters'] - expected_pseudo).to_numpy()
            residuals = data['residual'].astype(float).to_numpy()
            los_vector = (satXYZV[['x', 'y', 'z']] - guess_XYZb.T[:3])
            los_vector = los_vector.div(np.sqrt(np.square(los_vector).sum(axis=1)), axis='rows').to_numpy()
            # los_vector = ref_local.ecef2nedv(los_vector)

            features = np.concatenate((np.reshape(residuals, [-1, 1]), los_vector), axis=1)
            featureonlyall.append(features)
            if id_call:
                features=np.insert(features, 0, values=sat_numids, axis=1)

            #multi c edge_thre=5
            edge_thre = 2
            values=torch.tensor(features[:,1]) #
            diffs = np.abs(values[:, None] - values[None, :])
            diagvalues=torch.diag_embed(torch.tensor(np.ones([diffs.shape[0],])*100))
            diffs = diffs+diagvalues
            edge_index = torch.nonzero(diffs <= edge_thre, as_tuple=False).t()
            values_id=features[:,0]
            edges = []
            n=len(values_id)
            for i in range(n):
                tmp=values_id.copy()
                tmp[i]=1e4
                for j in range(n):
                    if values_id[i] < 100 and tmp[j] < 100:
                        edges.append([i, j])
                        edges.append([j, i])
                    elif 100< values_id[i] < 200 and 100< tmp[j] < 200:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 200< values_id[i] < 300 and 200< tmp[j] < 300:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 300< values_id[i] < 400 and 300< tmp[j] < 400:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 400< values_id[i] < 500 and 400< tmp[j] < 500:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 500< values_id[i] < 600 and 500< tmp[j] < 600:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 600< values_id[i] < 700 and 600< tmp[j] < 700:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 700< values_id[i] < 800 and 700< tmp[j] < 800:
                        edges.append((i, j))
                        edges.append((j, i))
                    elif 800< values_id[i] < 900 and 800< tmp[j] < 900:
                        edges.append((i, j))
                        edges.append((j, i))
            edge_index_cons = np.array(edges).T
            try:
                edge_index_all = np.concatenate((edge_index,edge_index_cons),axis=1)
            except:
                edge_index_all = edge_index
            edge_index_unique = np.unique(edge_index_all, axis=1, return_index=True)
            edge_index_m = edge_index_unique[0]
            edgenumall.append(edge_index_m.shape[-1])

            # edge_size=edge_index_m.shape[-1]
            # edge_index_shape = np.zeros([2, max_visible_sat*(max_visible_sat-1)])
            # edge_index_shape[:,:(edge_size)] = edge_index_m

            sample = {
                'features': features, #torch.Tensor(features)
                'true_correction': (true_XYZb - guess_XYZb)[:3],
                'guess': guess_XYZb,
                'edge_index': edge_index_m
            }
            featureall[timestep]=sample

        # if self.transform is not None:
        #     sample = self.transform(sample)
        # record
        featureonlyall=np.concatenate(featureonlyall)
        satsummaryall=np.concatenate(satsummaryall,0)
        edgenumall=np.array(edgenumall)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrmax', 'Nums']=max(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrmin', 'Nums']=min(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXmax', 'Nums']=max(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXmin', 'Nums']=min(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYmax', 'Nums']=max(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYmin', 'Nums']=min(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZmax', 'Nums']=max(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZmin', 'Nums']=min(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrmean', 'Nums']=np.mean(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrstd', 'Nums']=np.std(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXmean', 'Nums']=np.mean(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXstd', 'Nums']=np.std(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYmean', 'Nums']=np.mean(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYstd', 'Nums']=np.std(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZmean', 'Nums']=np.mean(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZstd', 'Nums']=np.std(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Edgenummean', 'Nums']=np.mean(edgenumall)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Edgenumstd', 'Nums']=np.std(edgenumall)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Edgenummax', 'Nums']=max(edgenumall)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Edgenummin', 'Nums']=min(edgenumall)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalSum', 'Nums']=np.sum(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalMean', 'Nums']=np.mean(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalMax', 'Nums']=np.max(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalMin', 'Nums']=np.min(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumSum', 'Nums']=np.sum(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumMean', 'Nums']=np.mean(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumMax', 'Nums']=np.max(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumMin', 'Nums']=np.min(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_NumMean', 'Nums']=np.mean(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_NumStd', 'Nums']=np.std(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_NumMax', 'Nums']=np.max(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_NumMin', 'Nums']=np.min(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_NumMean', 'Nums']=np.mean(satsummaryall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_NumStd', 'Nums']=np.std(satsummaryall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_NumMax', 'Nums']=np.max(satsummaryall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'BDS_NumMin', 'Nums']=np.min(satsummaryall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_NumMean', 'Nums']=np.mean(satsummaryall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_NumStd', 'Nums']=np.std(satsummaryall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_NumMax', 'Nums']=np.max(satsummaryall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GAL_NumMin', 'Nums']=np.min(satsummaryall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_NumMean', 'Nums']=np.mean(satsummaryall[:,5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_NumStd', 'Nums']=np.std(satsummaryall[:,5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_NumMax', 'Nums']=np.max(satsummaryall[:,5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'QZSS_NumMin', 'Nums']=np.min(satsummaryall[:,5])

        t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        print(f'Traj finished. {timestep}, {timecnt}, {np.sum(satsummaryall[:,0])}, {t}')
        # 'SatsigalSum', 'SatsigalMean', 'SatsigalMax', 'SatsigalMin',
        # 'SatNumMean', 'SatNumStd', 'SatNumMax', 'SatNumMin'
        # 'GPS_1C':0 , 'GPS_5Q':0, 'BDS_2I':0, 'BDS_5Q':0, 'GAL_1C':0, 'GAL_5Q':0,'QZSS_1C':0, 'QZSS_5Q'
        return featureall, sat_summary_multic

    def getitemECEF_rtkres(self, gnss_df, id_call,pbar_pos = 1):#, guess_XYZb=None
        # record sat num of all constellation, total sat num 53, in summary
        satnum=50
        gpsl1satnum=33
        #  GPS, G** +0 , GPS_5Q +100
        #  BDS, C** +200 BDS_5Q +600
        #  GLO_G1, R**   +300f
        cons_name = ['BDS']  # 只用单频解算？
        satnum_dic = {'BDS': 60}
        satname=[f'{cons_name[j]}{i:02}' for j in range(len(cons_name)) for i in range(1,satnum_dic[cons_name[j][:3]]+1) ]
        sat_summary_multic=pd.DataFrame({'Svid':satname,
                                        'Nums':np.zeros(len(satname))})
        pd_tmp=pd.DataFrame({'Svid':['Prrmax','Prrmin','LosXmax','LosXmin',
                                     'LosYmax','LosYmin','LosZmax','LosZmin',
                                     'CNRmax', 'CNRmin','EAmax','EAmin',
                                     'AAmax', 'AAmin',
                                     'Prrmean','Prrstd','LosXmean', 'LosXstd',
                                     'LosYmean','LosYstd','LosZmean','LosZstd',
                                     'CNRmean', 'CNRstd', 'EAmean','EAstd',
                                     'SatsigalSum','SatsigalMean','SatsigalMax','SatsigalMin',
                                     'SatNumSum','SatNumMean','SatNumMax','SatNumMin',
                                     'GPS_NumMean','GPS_NumStd','GPS_NumMax','GPS_NumMin'],
                                        'Nums':[-1e4,1e4,-1e4,1e4,-1e4,1e4,-1e4,1e4,
                                                -1e4,1e4,-1e4,1e4,-1e4,1e4,
                                                -1e4,1e4,-1e4,1e4,-1e4,1e4,-1e4,1e4,
                                                -1e4,1e4,-1e4,1e4,
                                                0,0,0,0,
                                                0,0,0,0,0,0,0,0]})
        #'GPS_1C':0 , 'GPS_5Q':0, 'BDS_2I':0, 'BDS_5Q':0, 'GAL_1C':0, 'GAL_5Q':0,'QZSS_1C':0, 'QZSS_5Q'
        sat_summary_multic=sat_summary_multic.append(pd_tmp, ignore_index = True) # 统计卫星次数、均值等

        # match unprocess gnss
        time_Finindex=self.baseline_df[(self.baseline_df['UTCtime']<=max(gnss_df['UTCtime'])) &
                                       (self.baseline_df['UTCtime']>=min(gnss_df['UTCtime']))].index.tolist()
        # min_gnss_UTCtime = min(gnss_df['UTCtime'])
        times=self.baseline_df.loc[:time_Finindex[-1],'UTCtime'].to_numpy()
        # baseline_llh=np.array([self.baseline_df['latitude(deg)'], self.baseline_df['longitude(deg)'],
        #                           self.baseline_df['height(m)']]).T
        # baseline_xyz=coord.geodetic2ecef(baseline_llh)
        # self.baseline_df['XEcefMeters']=baseline_xyz[:,0]
        # self.baseline_df['YEcefMeters']=baseline_xyz[:,1]
        # self.baseline_df['ZEcefMeters']=baseline_xyz[:,2]
        featureall={}
        featureonlyall=[]
        edgenumall=[]
        satsummaryall=[]
        timecnt=0
        timecnt_v=0
        timecnt_internal=1
        interrupt_count = 0
        interrupt_dic = {}
        check_interrupt = True
        pbar_internal = tqdm(times, desc="Features Aligning",
                             position=pbar_pos, leave=False)
        for timestep in pbar_internal: # 逐个时间戳处理
            try:
                data = gnss_df[gnss_df['UTCtime'] == timestep]
                # data_truth=self.truth_df[self.truth_df['UTCtime'] == timestep]
                data_baseline=self.baseline_df[self.baseline_df['UTCtime'] == timestep]
            except:
                raise ValueError('idx not found in dataset')

            if data.empty: # check if data is interrupt
                if check_interrupt:
                    interrupt_start = timestep
                    check_interrupt = False
                interrupt_count+=1 # 中断没有gnss观测数据
                # print(f'{timestep}:gnss interrupt={interrupt_count}')
                continue
                #featureall[timestep] = featureall[timestep - 1]

            if not check_interrupt:
                check_interrupt = True
                interrupt_dic[f'{interrupt_start}'] = interrupt_count
                interrupt_count = 0

            satsig_num=len(data) # data 为当前时间点所有卫星数据，这里统计当前的卫星数量
            # debug
            timecnt+=1
            if timecnt>timecnt_v:
                # t=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                # print(f'{timestep}, {satsig_num},{t}')
                timecnt_v+=timecnt_internal
            #  GPS_1C, G** +0
            #  BDS_2I, C** +100
            #  GAL_1C, E** +200
            sat_ids=[]
            sat_numids=[]
            signum={'BDS':0}
            signum=pd.DataFrame([signum])
            rownames = data.index
            for id in rownames:
                Svid=int(data.loc[id,'satID'])
                # frequencyid=int(data.loc[id,'frequencyid'])
                sat_ids.append(data.loc[id,'satID']) # 存储当前时间点卫星id
                Svid_=''
                sat_numids.append(Svid+0)
                signum['BDS'] += 1
                Svid_=f'BDS{Svid:02}'

                # sat_ids.append(Svid_)
                sat_summary_multic.loc[sat_summary_multic['Svid'] == Svid_, 'Nums'] += 1 # 统计卫星次数+1
            sat_num,satnames,satnamepos=no_repeat_num(sat_ids) # 有重复的卫星数据
            satsummary=[sat_num,satsig_num]+list(signum.loc[0,:])
            satsummaryall.append(np.array(satsummary).reshape(1,len(satsummary))) # 每个时间戳卫星的数量，用于后面来对齐

            # Select random initialization
            true_XYZb = np.array([data_baseline['gt_X_ecef'], data_baseline['gt_Y_ecef'], data_baseline['gt_Z_ecef']])
            guess_XYZb = np.array(
                [data_baseline['X_ecef'], data_baseline['Y_ecef'],
                 data_baseline['Z_ecef']])
            # guess_XYZb = np.array([data_baseline['XEcefMeters_spp_smoothing'], data_baseline['YEcefMeters_spp_smoothing'], data_baseline['ZEcefMeters_spp_smoothing']])
            expected_pseudo, satXYZV = expected_measurements_Haige(data, guess_XYZb)

            # Primary feature extraction
            satX = data.loc[:, "SvPositionXEcefMeters"].to_numpy()
            satY = data.loc[:, "SvPositionYEcefMeters"].to_numpy()
            satZ = data.loc[:, "SvPositionZEcefMeters"].to_numpy()
            satXYZV = pd.DataFrame()
            satXYZV['x'] = satX
            satXYZV['y'] = satY
            satXYZV['z'] = satZ

            Code_residuals = data['pseudorange'].values - expected_pseudo
            #RTKstate = data_baseline['RTKstate'].to_numpy()
            CNR = data['CNR'].astype(float).to_numpy()
            Ele = data['EA'].astype(float).to_numpy()
            AA = data['AA'].astype(float).to_numpy()
            #HDDP = data_baseline['HDOP'].to_numpy()
            Code_pseudorange = data['pseudorange'].astype(float) # 伪距，只用第一频段

            try:
                los_vector = (satXYZV[['x', 'y', 'z']] - guess_XYZb.T[:3])
            except:
                raise ValueError(f'error in timestep {timestep}')
            los_vector = los_vector.div(np.sqrt(np.square(los_vector).sum(axis=1)), axis='rows').to_numpy() # 该时间戳所有卫星的los
            # los_vector = ref_local.ecef2nedv(los_vector)

            features = np.concatenate((np.reshape(Code_residuals, [-1, 1]), los_vector,np.reshape(CNR, [-1, 1]),
                                       np.reshape(Ele, [-1, 1]), np.reshape(AA, [-1, 1])), axis=1)

            featureonlyall.append(features) # 所有卫星los的列表
            if id_call:
                features=np.insert(features, 0, values=sat_numids, axis=1) # 在第0列增加该时间戳每个卫星的数字id

            """
            gnss_feature: 0:satid,1:伪距残差,2-4:视距矢量,5：CNR,6:高度角，7：方位角
            """

            # edge_size=edge_index_m.shape[-1]
            # edge_index_shape = np.zeros([2, max_visible_sat*(max_visible_sat-1)])
            # edge_index_shape[:,:(edge_size)] = edge_index_m

            sample = {
                'features': features, #torch.Tensor(features)
                'true_correction': (true_XYZb - guess_XYZb)[:3],
                'guess': guess_XYZb,
            }
            featureall[timestep]=sample

        # if self.transform is not None:
        #     sample = self.transform(sample)
        # record
        featureonlyall=np.concatenate(featureonlyall)
        satsummaryall=np.concatenate(satsummaryall,0)
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrmax', 'Nums']=max(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrmin', 'Nums']=min(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXmax', 'Nums']=max(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXmin', 'Nums']=min(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYmax', 'Nums']=max(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYmin', 'Nums']=min(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZmax', 'Nums']=max(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZmin', 'Nums']=min(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'CNRmax', 'Nums']=max(featureonlyall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'CNRmin', 'Nums']=min(featureonlyall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'EAmax', 'Nums'] = max(featureonlyall[:, 5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'EAmin', 'Nums'] = min(featureonlyall[:, 5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'AAmax', 'Nums'] = max(featureonlyall[:, 6])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'AAmin', 'Nums'] = min(featureonlyall[:, 6])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrmean', 'Nums']=np.mean(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'Prrstd', 'Nums']=np.std(featureonlyall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXmean', 'Nums']=np.mean(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosXstd', 'Nums']=np.std(featureonlyall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYmean', 'Nums']=np.mean(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosYstd', 'Nums']=np.std(featureonlyall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZmean', 'Nums']=np.mean(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'LosZstd', 'Nums']=np.std(featureonlyall[:,3])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'CNRmean', 'Nums']=np.mean(featureonlyall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'CNRstd', 'Nums']=np.std(featureonlyall[:,4])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'EAmean', 'Nums']=np.mean(featureonlyall[:,5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'EAstd', 'Nums']=np.std(featureonlyall[:,5])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'AAmean', 'Nums']=np.mean(featureonlyall[:,6])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'AAstd', 'Nums']=np.std(featureonlyall[:,6])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalSum', 'Nums']=np.sum(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalMean', 'Nums']=np.mean(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalMax', 'Nums']=np.max(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatsigalMin', 'Nums']=np.min(satsummaryall[:,1])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumSum', 'Nums']=np.sum(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumMean', 'Nums']=np.mean(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumMax', 'Nums']=np.max(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'SatNumMin', 'Nums']=np.min(satsummaryall[:,0])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_NumMean', 'Nums']=np.mean(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_NumStd', 'Nums']=np.std(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_NumMax', 'Nums']=np.max(satsummaryall[:,2])
        sat_summary_multic.loc[sat_summary_multic.loc[:, 'Svid'] == 'GPS_NumMin', 'Nums']=np.min(satsummaryall[:,2])

        # t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        # print(f'Traj finished. {timestep}, {timecnt}, {np.sum(satsummaryall[:,0])}, {t}')

        # 'SatsigalSum', 'SatsigalMean', 'SatsigalMax', 'SatsigalMin',
        # 'SatNumMean', 'SatNumStd', 'SatNumMax', 'SatNumMin'
        # 'GPS_1C':0 , 'GPS_5Q':0, 'BDS_2I':0, 'BDS_5Q':0, 'GAL_1C':0, 'GAL_5Q':0,'QZSS_1C':0, 'QZSS_5Q'
        return featureall, sat_summary_multic, interrupt_dic

def solve_gt_b_GSDC2022(dframe, gt_slice, max_iter=20, tol=1e-3):
    gt_ecef = np.zeros([1, 3])
    gt_ecef[0, 0] = gt_slice["ecefX"]
    gt_ecef[0, 1] = gt_slice["ecefY"]
    gt_ecef[0, 2] = gt_slice["ecefZ"]

    sat_pos = np.hstack((dframe["SvPositionXEcefMeters"].to_numpy().reshape(-1, 1),
                         dframe["SvPositionYEcefMeters"].to_numpy().reshape(-1, 1),
                         dframe["SvPositionZEcefMeters"].to_numpy().reshape(-1, 1)))
    gt_pos = np.tile(gt_ecef, (sat_pos.shape[0], 1))

    gt_ranges = np.linalg.norm(gt_pos - sat_pos, axis=1)

    G = np.ones((sat_pos.shape[0], 1))
    #     G[:,:3] = np.divide(gt_pos - sat_pos,gt_ranges.reshape(-1,1))

    W = np.diag(1. / dframe["RawPseudorangeUncertaintyMeters"] ** 2)
    rb = 0.
    for _ in range(max_iter):
        rho_diff = dframe["PrM"].to_numpy() \
                   - gt_ranges \
                   - rb

        rho_diff = rho_diff.reshape(-1, 1)

        delta = np.linalg.pinv(W.dot(G)).dot(W).dot(rho_diff)
        rb_new = rb + delta
        rb = rb_new
        if np.abs(delta) < tol:
            break
    return rb_new

def solve_wls_b_GSDC2022(dframe, gt_slice, max_iter=20, tol=1e-3):
    gt_ecef = np.zeros([1, 3])
    gt_ecef[0, 0] = dframe["WlsPositionXEcefMeters"][dframe.index[0]]
    gt_ecef[0, 1] = dframe["WlsPositionYEcefMeters"][dframe.index[0]]
    gt_ecef[0, 2] = dframe["WlsPositionZEcefMeters"][dframe.index[0]]

    sat_pos = np.hstack((dframe["SvPositionXEcefMeters"].to_numpy().reshape(-1, 1),
                         dframe["SvPositionYEcefMeters"].to_numpy().reshape(-1, 1),
                         dframe["SvPositionZEcefMeters"].to_numpy().reshape(-1, 1)))
    gt_pos = np.tile(gt_ecef, (sat_pos.shape[0], 1))

    gt_ranges = np.linalg.norm(gt_pos - sat_pos, axis=1)

    G = np.ones((sat_pos.shape[0], 1))
    #     G[:,:3] = np.divide(gt_pos - sat_pos,gt_ranges.reshape(-1,1))

    W = np.diag(1. / dframe["RawPseudorangeUncertaintyMeters"] ** 2)
    rb = 0.
    for _ in range(max_iter):
        rho_diff = dframe["PrM"].to_numpy() \
                   - gt_ranges \
                   - rb

        rho_diff = rho_diff.reshape(-1, 1)

        delta = np.linalg.pinv(W.dot(G)).dot(W).dot(rho_diff)
        rb_new = rb + delta
        rb = rb_new
        if np.abs(delta) < tol:
            break
    return rb_new

def solve_kf_b_GSDC2022(dframe, baseline_df, max_iter=20, tol=1e-3):
    gt_ecef = np.zeros([1, 3])
    gt_ecef[0, 0] = baseline_df["XEcefMeters_kf_igst"]
    gt_ecef[0, 1] = baseline_df["YEcefMeters_kf_igst"]
    gt_ecef[0, 2] = baseline_df["ZEcefMeters_kf_igst"]

    sat_pos = np.hstack((dframe["SvPositionXEcefMeters"].to_numpy().reshape(-1, 1),
                         dframe["SvPositionYEcefMeters"].to_numpy().reshape(-1, 1),
                         dframe["SvPositionZEcefMeters"].to_numpy().reshape(-1, 1)))
    gt_pos = np.tile(gt_ecef, (sat_pos.shape[0], 1))

    gt_ranges = np.linalg.norm(gt_pos - sat_pos, axis=1)

    G = np.ones((sat_pos.shape[0], 1))
    #     G[:,:3] = np.divide(gt_pos - sat_pos,gt_ranges.reshape(-1,1))

    W = np.diag(1. / dframe["RawPseudorangeUncertaintyMeters"] ** 2)
    rb = 0.
    for _ in range(max_iter):
        rho_diff = dframe["PrM"].to_numpy() \
                   - gt_ranges \
                   - rb

        rho_diff = rho_diff.reshape(-1, 1)

        delta = np.linalg.pinv(W.dot(G)).dot(W).dot(rho_diff)
        rb_new = rb + delta
        rb = rb_new
        if np.abs(delta) < tol:
            break
    return rb_new

def expected_measurements_GSDC2022(dframe, guess_XYZb):
    satX = dframe.loc[:, "SvPositionXEcefMeters"].to_numpy()
    satY = dframe.loc[:, "SvPositionYEcefMeters"].to_numpy()
    satZ = dframe.loc[:, "SvPositionZEcefMeters"].to_numpy()
    satvX = dframe.loc[:, "SvVelocityXEcefMetersPerSecond"].to_numpy()
    satvY = dframe.loc[:, "SvVelocityYEcefMetersPerSecond"].to_numpy()
    satvZ = dframe.loc[:, "SvVelocityZEcefMetersPerSecond"].to_numpy()
    gt_ranges = np.sqrt((satX - guess_XYZb[0]) ** 2 \
                        + (satY - guess_XYZb[1]) ** 2 \
                        + (satZ - guess_XYZb[2]) ** 2)
    #     gt_ranges = gt_ranges.values
    expected_rho = gt_ranges + guess_XYZb[3] ## calculate expected_pseudorange with calculated bias
    satXYZV = pd.DataFrame()
    satXYZV['x'] = satX
    satXYZV['y'] = satY
    satXYZV['z'] = satZ
    satXYZV['vx'] = satvX
    satXYZV['vy'] = satvY
    satXYZV['vz'] = satvZ
    return expected_rho, satXYZV

def expected_measurements_GSDC2022_withoutbias(dframe, guess_XYZb):
    satX = dframe.loc[:, "SvPositionXEcefMeters"].to_numpy()
    satY = dframe.loc[:, "SvPositionYEcefMeters"].to_numpy()
    satZ = dframe.loc[:, "SvPositionZEcefMeters"].to_numpy()
    satvX = dframe.loc[:, "SvVelocityXEcefMetersPerSecond"].to_numpy()
    satvY = dframe.loc[:, "SvVelocityYEcefMetersPerSecond"].to_numpy()
    satvZ = dframe.loc[:, "SvVelocityZEcefMetersPerSecond"].to_numpy()
    gt_ranges = np.sqrt((satX - guess_XYZb[0]) ** 2 \
                        + (satY - guess_XYZb[1]) ** 2 \
                        + (satZ - guess_XYZb[2]) ** 2)
    #     gt_ranges = gt_ranges.values
    expected_rho = gt_ranges #+ guess_XYZb[3] ## calculate expected_pseudorange with calculated bias
    satXYZV = pd.DataFrame()
    satXYZV['x'] = satX
    satXYZV['y'] = satY
    satXYZV['z'] = satZ
    satXYZV['vx'] = satvX
    satXYZV['vy'] = satvY
    satXYZV['vz'] = satvZ
    return expected_rho, satXYZV


def expected_measurements_Haige(dframe, guess_XYZb):
    satX = dframe.loc[:, "SvPositionXEcefMeters"].to_numpy()
    satY = dframe.loc[:, "SvPositionYEcefMeters"].to_numpy()
    satZ = dframe.loc[:, "SvPositionZEcefMeters"].to_numpy()
    gt_ranges = np.sqrt((satX - guess_XYZb[0]) ** 2 \
                        + (satY - guess_XYZb[1]) ** 2 \
                        + (satZ - guess_XYZb[2]) ** 2)
    #     gt_ranges = gt_ranges.values
    # expected_rho = gt_ranges + guess_XYZb[3] ## calculate expected_pseudorange with calculated bias
    satXYZV = pd.DataFrame()
    satXYZV['x'] = satX
    satXYZV['y'] = satY
    satXYZV['z'] = satZ
    return gt_ranges, satXYZV