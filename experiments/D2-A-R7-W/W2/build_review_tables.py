#!/usr/bin/env python3
"""Build compact W2 reviews from frozen U6/V2/V3 outputs only."""
from __future__ import annotations
import csv, json, re
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
W=ROOT/'experiments/D2-A-R7-W/W2'
BASE=ROOT/'experiments/D2-A-R7-UV'

def read_json(path): return json.loads((ROOT/path).read_text(encoding='utf-8'))
def rows(path):
    with (ROOT/path).open(newline='',encoding='utf-8') as f: return list(csv.DictReader(f))
def dump_csv(name, fieldnames, data):
    with (W/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fieldnames,lineterminator="\n"); w.writeheader(); w.writerows(data)
def compact(x): return json.dumps(x,ensure_ascii=False,separators=(',',':')) if x is not None else ''
def rate(x): return x.get('rate') if isinstance(x,dict) else x
def ci(x): return x.get('exact_interval95') if isinstance(x,dict) else None

def training_traversals(m):
    try:
        scenes = int(m.get('training_scene_count') or 0)
        exposure = int(m.get('training_exposure') or 0)
    except (TypeError, ValueError):
        return 'NOT_APPLICABLE'
    if scenes <= 0:
        return 'NOT_APPLICABLE'
    quotient, remainder = divmod(exposure, scenes)
    return str(quotient) if remainder == 0 else f'{exposure / scenes:g}'

def u_results():
    det=rows('experiments/D2-A-R7-UV/U6/detection_capability.csv')
    param={(r['method_id'],r['workpoint'],r['snr_db']):r for r in rows('experiments/D2-A-R7-UV/U6/continuous_parameter_capability.csv')}
    fa=defaultdict(list)
    for r in rows('experiments/D2-A-R7-UV/U6/h0_false_alarm_capability.csv'): fa[(r['method_id'],r['workpoint'])].append(r)
    model={r['model_id']:r for r in rows('experiments/D2-A-R7-UV/U6/model_training_information.csv')}
    runtime={r['method_id']:r for r in rows('experiments/D2-A-R7-UV/U6/inference_cost.csv')}
    out=[]
    for d in det:
        key=(d['method_id'],d['workpoint'],d['snr_db']); p=param[key]; frows=fa[(d['method_id'],d['workpoint'])]; f=frows[0]
        m=model.get(d['method_id'],{})
        pair={'U-FFTDense':'B1','U-RawDense':'B0'}.get(d['method_id'],'descriptive')
        out.append({
            'stage':'U6','method':d['method_id'],'registered_reference':pair,
            'model_role':m.get('model_role','traditional fixed score'),
            'architecture_or_method':m.get('architecture',d['method_id']),
            'input_representation':m.get('input_representation','registered R7-T IQ/FFT score'),
            'fixed_physics_operator':m.get('fixed_physics_operator','none'),
            'parameter_count':m.get('parameter_count','NOT_APPLICABLE'),
            'training_seed':m.get('training_seed','NOT_APPLICABLE'),
            'training_scenes':m.get('training_scene_count','NOT_APPLICABLE'),
            'training_exposure':m.get('training_exposure','NOT_APPLICABLE'),
            'optimizer_updates':m.get('optimizer_updates','NOT_APPLICABLE'),
            'fixed_data_traversals':training_traversals(m),
            'best_update':m.get('best_update','NOT_APPLICABLE'),'training_wall_seconds':m.get('training_wall_seconds','NOT_APPLICABLE'),
            'checkpoint_sha256':m.get('checkpoint_sha256','NOT_APPLICABLE'),
            'dataset':'L1','split':'H0-VER/H1-DEV','scenario':'L1_AWGN','snr_db':d['snr_db'],
            'threshold_mode':'L1_CALIBRATED','workpoint':d['workpoint'],'pfa_unit':d['threshold_unit'],'pfa_target':d['target_pfa'],
            'pfa_cpi_or_cell_conditional':d['pfa_cpi_h0'] if d['threshold_unit']=='CPI' else d['pfa_cell_h0'],
            'pfa_conditional_ci95':d['pfa_cpi_h0_exact_ci95'] if d['threshold_unit']=='CPI' else d['pfa_cell_h0_cluster_ci95'],
            'pfa_cpi_pooled':f['pfa_cpi_pooled'],'pfa_cpi_pooled_exact_ci95':f['pfa_cpi_pooled_exact_mixture_ci95'],
            'pfa_cpi_pooled_cluster_ci95':f['pfa_cpi_pooled_scene_bootstrap_ci95'],'pfa_cell_pooled':f['pfa_cell_pooled'],
            'pfa_cell_pooled_cluster_ci95':f['pfa_cell_pooled_scene_bootstrap_ci95'],
            'pd_any_candidate':d['pd_any_candidate'],'target_near_recall':d['target_near_recall'],
            'correct_associated_pd':d['correct_associated_pd'],'correct_associated_ci95':d['correct_associated_pd_ci95'],
            'joint_success':d['joint_success'],'joint_ci95':d['joint_success_ci95'],
            'all_h1_range_rmse_cells':p['range_rmse_all_h1_cells'],'detected_h1_range_rmse_cells':p['range_rmse_detected_cells'],
            'all_h1_wrapped_doppler_rmse_hz':p['doppler_rmse_all_h1_hz'],'detected_h1_wrapped_doppler_rmse_hz':p['doppler_rmse_detected_hz'],
            'n_h0_conditional':d['n_h0'],'n_h0_pooled':f['n_h0_pooled'],'n_valid_cuts_per_snr':f['valid_cut_count_snr'],'n_h1':d['n_h1'],
            'candidate_mean_h1':d['mean_local_peak_candidates'],'null_output_count':d['null_output_count'],
            'score_plus_post_ms_per_cpi':runtime.get(d['method_id'],{}).get('score_plus_post_ms_per_cpi',''),
            'timing_boundary':runtime.get(d['method_id'],{}).get('timing_boundary','see U6 inference_cost.csv'),
            'source':'U6/detection_capability.csv; U6/continuous_parameter_capability.csv; U6/h0_false_alarm_capability.csv; U6/model_training_information.csv; U6/inference_cost.csv'
        })
    return out

def v_model_info():
    u={r['model_id']:r for r in rows('experiments/D2-A-R7-UV/U6/model_training_information.csv')}
    v={}
    for m in ('V-FFT-Dense','V-DPCA-Dense'):
        x=read_json(f'experiments/D2-A-R7-UV/V2/{m.lower().replace("-","_")}/checkpoint_manifest.json')
        # V1 freezes common matched training inputs/seeds; V2 manifest binds the selected checkpoint.
        v[m]={'parameter_count':x['parameter_count'],'training_seed':'202611309000001','training_scene_count':51200,
              'training_exposure':x['paired_scene_exposures'],'optimizer_updates':x['optimizer_updates'],
              'fixed_data_traversals':x['fixed_data_traversals'],'best_update':x['best_checkpoint']['update'],
              'checkpoint_sha256':x['best_checkpoint']['sha256'],'training_wall_seconds':x['training_seconds'],
              'architecture':'width-32 matched Dense CNN readout (2 residual blocks)',
              'input_representation':'log1p native FFT power feature map' if m=='V-FFT-Dense' else 'log1p geometric DPCA native FFT power feature map'}
    # U-FFTDense is frozen from U4 and only evaluated in V2/V3.
    v['U-FFTDense']=u['U-FFTDense']
    return v

def v_results():
    out=[]; models=v_model_info()
    runtime_v3={r['method_id']:r for r in rows('experiments/D2-A-R7-UV/V3/runtime_cost_table.csv')}
    for stage in ('V2','V3'):
        h1=read_json(f'experiments/D2-A-R7-UV/{stage}/h1_development_metrics.json')
        h0=read_json(f'experiments/D2-A-R7-UV/{stage}/h0_verification.json')
        modes=('L1_TRANSFER','L2_RECALIBRATED','L3_RECALIBRATED')
        for method,by_mode in h1['methods'].items():
            for mode,by_wp in by_mode.items():
                for wp,by_stratum in by_wp.items():
                    for stratum,hs in by_stratum.items():
                        level,scenario,snrpart=stratum.split('|',2)
                        snr=snrpart.split('=',1)[1]
                        hf=h0['methods']['L3'][method].get(mode,{}).get(wp,{})
                        hs0=hf.get('per_stratum',{}).get(stratum,{})
                        pool=hf.get('pooled',{})
                        allp=hs['all_h1_unthresholded_top_score_parameters']
                        detp=hs['threshold_detected_h1_parameters']
                        mi=models.get(method,{})
                        source=f'experiments/D2-A-R7-UV/{stage}/h1_development_metrics.json; {stage}/h0_verification.json (L3 verification where archived); V2 checkpoint manifest/U4 checkpoint manifest'
                        out.append({
                            'evaluation_stage':stage,'method':method,'registered_reference':
                            {'U-FFTDense':'B1','V-DPCA-Dense':'B3 and V-FFT-Dense','V-FFT-Dense':'V-DPCA-Dense'}.get(method,'registered physical reference'),
                            'model_role':'truth-only learned dense detector' if method in models else ('fixed physical DPCA+FFT detector' if method=='B3' else 'fixed FFT/CA-CFAR detector'),
                            'architecture_or_method':mi.get('architecture',method), 'input_representation':mi.get('input_representation','native physical FFT/CFAR score'),
                            'parameter_count':mi.get('parameter_count','NOT_APPLICABLE'),'training_seed':mi.get('training_seed','NOT_APPLICABLE'),
                            'training_scenes':mi.get('training_scene_count','NOT_APPLICABLE'),'training_exposure':mi.get('training_exposure','NOT_APPLICABLE'),
                            'optimizer_updates':mi.get('optimizer_updates','NOT_APPLICABLE'),'fixed_data_traversals':mi.get('fixed_data_traversals','NOT_APPLICABLE'),
                            'best_update':mi.get('best_update','NOT_APPLICABLE'),'checkpoint_sha256':mi.get('checkpoint_sha256','NOT_APPLICABLE'),
                            'data_level':level,'scenario':scenario,'snr_db':snr,'data_split':'L3 H1-DEV',
                            'threshold_mode':mode,'threshold_source_level':hs.get('threshold_source_level',''), 'workpoint':wp,
                            'h0_verification_at_h1_level_available':bool(hf),'h0_verification_level':'L3' if hf else 'NOT_IN_ARCHIVE',
                            'pfa_unit':'CPI' if wp=='cpi_pfa_0.01' else 'cell','pfa_target':'0.01' if wp=='cpi_pfa_0.01' else ('0.01' if wp.endswith('1e-2') else '0.001'),
                            'pfa_cpi_stratum':hs0.get('pfa_cpi'),'pfa_cpi_stratum_exact_ci95':hs0.get('pfa_cpi_exact_interval95'),
                            'pfa_cell_stratum':hs0.get('pfa_cell_pooled'),'pfa_cell_stratum_cluster_ci95':hs0.get('pfa_cell_scene_cluster_bootstrap_ci'),
                            'pfa_cpi_l3_pooled':pool.get('pfa_cpi'),'pfa_cpi_l3_pooled_exact_ci95':pool.get('pfa_cpi_exact_equal_weight_mixture_interval95'),
                            'pfa_cpi_l3_cluster_ci95':pool.get('pfa_cpi_scene_cluster_bootstrap_ci'),
                            'pfa_cell_l3_pooled':pool.get('pfa_cell_pooled'),'pfa_cell_l3_cluster_ci95':pool.get('pfa_cell_scene_cluster_bootstrap_ci'),
                            'pd_any_candidate':rate(hs['pd_any_candidate']),'pd_any_candidate_ci95':ci(hs['pd_any_candidate']),
                            'target_near_recall':rate(hs['target_near_candidate_recall']),'target_near_ci95':ci(hs['target_near_candidate_recall']),
                            'correct_associated_pd':rate(hs['correct_associated_pd']),'correct_associated_ci95':ci(hs['correct_associated_pd']),
                            'joint_success':rate(hs['joint_success']),'joint_ci95':ci(hs['joint_success']),
                            'all_h1_range_rmse_cells':allp.get('range_rmse_cells'),'all_h1_wrapped_doppler_rmse_hz':allp.get('doppler_rmse_hz'),
                            'detected_h1_n':detp.get('n'),'detected_h1_range_rmse_cells':detp.get('range_rmse_cells'),'detected_h1_wrapped_doppler_rmse_hz':detp.get('doppler_rmse_hz'),
                            'null_output_count':hs.get('null_output_count'),'n_h0_conditional':hs0.get('n_h0_scenes'),'n_h0_l3_pooled':pool.get('n_h0_scenes'),
                            'n_valid_cuts_l3_pooled':pool.get('valid_cut_count'),'n_h1':hs.get('n_h1'),
                            'runtime_score_plus_post_ms_per_cpi':runtime_v3.get(method,{}).get('score_plus_post_ms_per_cpi','NOT_REPORTED_FOR_V2') if stage=='V3' else 'NOT_REPORTED_FOR_V2','runtime_note':'V3 score plus post; excludes shared generation and disk I/O; not full-system latency' if stage=='V3' else 'V2 timing not copied into this summary',
                            'evidence_source':source
                        })
    return out

def false_alarm():
    out=[]
    # U6 pooled and conditional false-alarm evidence.
    fa=defaultdict(list)
    for r in rows('experiments/D2-A-R7-UV/U6/h0_false_alarm_capability.csv'): fa[(r['method_id'],r['workpoint'])].append(r)
    for (method,wp),rs in sorted(fa.items()):
        f=rs[0]; unit='cell' if wp.startswith('cell') else 'CPI'; target=0.01 if wp.endswith('1e-2') or wp=='cpi_pfa_0.01' else 0.001
        cellvals=[float(x['pfa_cell_snr']) for x in rs]; cpivals=[float(x['pfa_cpi_snr']) for x in rs]
        rand=[float(x['random_cut_pfa_snr']) for x in rs]; fixed=[json.loads(x['fixed_cut_pfa_min_median_max_snr']) for x in rs]
        out.append({'stage':'U6','data_level':'L1','method':method,'threshold_mode':'L1_CALIBRATED','threshold_source_level':'L1','workpoint':wp,
         'nominal_pfa_unit':unit,'nominal_pfa_target':target,'n_h0_pooled':f['n_h0_pooled'],'n_h0_per_stratum':f['n_h0_snr'],
         'valid_cuts_per_cpi':','.join(sorted(set(str(int(x['valid_cut_count_snr'])//int(x['n_h0_snr'])) for x in rs))),'valid_cuts_total_pooled':sum(int(x['valid_cut_count_snr']) for x in rs),
         'pfa_cell_pooled':f['pfa_cell_pooled'],'pfa_cell_pooled_interval95':f['pfa_cell_pooled_scene_bootstrap_ci95'],
         'pfa_cpi_pooled':f['pfa_cpi_pooled'],'pfa_cpi_pooled_exact_interval95':f['pfa_cpi_pooled_exact_mixture_ci95'],'pfa_cpi_pooled_cluster_interval95':f['pfa_cpi_pooled_scene_bootstrap_ci95'],
         'pfa_cell_conditional_min':min(cellvals),'pfa_cell_conditional_max':max(cellvals),'pfa_cpi_conditional_min':min(cpivals),'pfa_cpi_conditional_max':max(cpivals),
         'random_cut_pfa_conditional_min':min(rand),'random_cut_pfa_conditional_max':max(rand),'fixed_cut_conditional_min_median_max':compact([min(x[0] for x in fixed),min(x[1] for x in fixed),max(x[2] for x in fixed)]),
         'fixed_cut_familywise_upper_max':max(float(x['fixed_cut_familywise_cp_upper_snr']) for x in rs),
         'pfa_cell_1e-6_qualification':'NOT_VERIFIED','interpretation':'Pooled cell/CPI intervals and conditional SNR rates are separate; finite pooled calibration does not establish 1e-6.'})
    # V2/V3 H0 summaries by verification level, mode, workpoint.
    for stage in ('V2','V3'):
        d=read_json(f'experiments/D2-A-R7-UV/{stage}/h0_verification.json')
        for level,by_method in d['methods'].items():
            for method,by_mode in by_method.items():
                for mode,by_wp in by_mode.items():
                    for wp,s in by_wp.items():
                        pool=s['pooled']; ss=list(s['per_stratum'].values());
                        cell=[float(x['pfa_cell_pooled']) for x in ss]; cpi=[float(x['pfa_cpi']) for x in ss]
                        random=[float(x['random_cut_pfa']) for x in ss]
                        fixed=[x['fixed_cut_pfa_min_median_max'] for x in ss]
                        target=0.01 if wp.endswith('1e-2') or wp=='cpi_pfa_0.01' else 0.001
                        out.append({'stage':stage,'data_level':level,'method':method,'threshold_mode':mode,'threshold_source_level':s.get('threshold_source_level',''),
                         'workpoint':wp,'nominal_pfa_unit':'CPI' if wp=='cpi_pfa_0.01' else 'cell','nominal_pfa_target':target,
                         'n_h0_pooled':pool.get('n_h0_scenes',pool.get('n_h0_scenes')),'n_h0_per_stratum':min(int(x['n_h0_scenes']) for x in ss),
                         'valid_cuts_per_cpi':','.join(sorted(set(str(x['valid_cuts_per_scene']) for x in ss))),'valid_cuts_total_pooled':pool.get('valid_cut_count'),
                         'pfa_cell_pooled':pool.get('pfa_cell_pooled'),'pfa_cell_pooled_interval95':pool.get('pfa_cell_scene_cluster_bootstrap_ci'),
                         'pfa_cpi_pooled':pool.get('pfa_cpi'),'pfa_cpi_pooled_exact_interval95':pool.get('pfa_cpi_exact_equal_weight_mixture_interval95'),
                         'pfa_cpi_pooled_cluster_interval95':pool.get('pfa_cpi_scene_cluster_bootstrap_ci'),
                         'pfa_cell_conditional_min':min(cell),'pfa_cell_conditional_max':max(cell),'pfa_cpi_conditional_min':min(cpi),'pfa_cpi_conditional_max':max(cpi),
                         'random_cut_pfa_conditional_min':min(random),'random_cut_pfa_conditional_max':max(random),
                         'fixed_cut_conditional_min_median_max':compact([min(x[0] for x in fixed),min(x[1] for x in fixed),max(x[2] for x in fixed)]),
                         'fixed_cut_familywise_upper_max':max(float(x.get('fixed_cut_bonferroni_cp_upper_max_over_snr_and_cuts',x.get('fixed_cut_bonferroni_cp_upper_max',0))) for x in ss),
                         'pfa_cell_1e-6_qualification':'NOT_VERIFIED','interpretation':'H0 verification is at the row data level under the named threshold source; L3 H1 rows are separately listed in v_results_review.csv.'})
    return out

if __name__=='__main__':
    W.mkdir(parents=True,exist_ok=True)
    u=u_results(); v=v_results(); f=false_alarm()
    dump_csv('u_results_review.csv',list(u[0]),u)
    dump_csv('v_results_review.csv',list(v[0]),v)
    dump_csv('false_alarm_evidence_status.csv',list(f[0]),f)
    print(f'U rows={len(u)}; V rows={len(v)}; false-alarm rows={len(f)}')
