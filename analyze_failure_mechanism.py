import os
from pathlib import Path
import pandas as pd, numpy as np, re, json
from sklearn.metrics import confusion_matrix
ROOT=Path(os.environ.get('SQUAT_ROOT','squat_experiments')).expanduser()
if not ROOT.exists():
    raise SystemExit(f'Experiment artifacts not found at {ROOT}. Set SQUAT_ROOT to the directory that holds reference_latest/ and results/.')
IN=ROOT/'reference_latest/baseline_B_ensemble_outer_predictions.csv'; OUT=ROOT/'results/failure_mechanism'; OUT.mkdir(parents=True,exist_ok=True)
d=pd.read_csv(IN); d['wrong_true']=(d.raw_label!=0).astype(int); d['p_wrong']=d.p1+d.p2; d['wrong_pred']=(d.p_wrong>=d.p0).astype(int); d['binary_correct']=(d.wrong_true==d.wrong_pred); d['subject']=d.trial_id.str.extract(r'Subject_(\d+)')[0].astype(int); d['trial_key']=d.trial_id.str.replace(r'^.*/(Subject_\d+/.*)$',r'\1',regex=True)
# aggregate trial probabilities/prediction
tr=d.groupby(['fold','trial_key','subject'],as_index=False).agg(raw_label=('raw_label','first'),p0=('p0','mean'),p1=('p1','mean'),p2=('p2','mean'),n_windows=('raw_label','size')); tr['true_wrong']=(tr.raw_label!=0).astype(int); tr['p_wrong']=tr.p1+tr.p2; tr['pred_wrong']=(tr.p_wrong>=tr.p0).astype(int); tr['correct']=(tr.true_wrong==tr.pred_wrong); tr['error_direction']=np.select([(tr.true_wrong==0)&(tr.pred_wrong==1),(tr.true_wrong==1)&(tr.pred_wrong==0)],['Correct_to_Wrong','Wrong_to_Correct'],'Correct')
tr.to_csv(OUT/'trial_failure_table.csv',index=False)
# error direction counts and wrong-to-correct decomposition
direction=tr.groupby('error_direction').size().rename('n_trials').reset_index(); direction.to_csv(OUT/'error_direction_counts.csv',index=False)
wrong_correct=tr[(tr.true_wrong==1)&(tr.pred_wrong==0)].groupby('raw_label').size().rename('n_wrong_to_correct').reset_index(); wrong_correct['class_name']=wrong_correct.raw_label.map({1:'Error-1',2:'Error-2'}); wrong_correct['fraction_of_wrong_to_correct']=wrong_correct.n_wrong_to_correct/wrong_correct.n_wrong_to_correct.sum(); wrong_correct.to_csv(OUT/'wrong_to_correct_breakdown.csv',index=False)
# subject diagnostics: class-specific trial recall and counts
sub=[]
for (s,c),g in tr.groupby(['subject','raw_label']): sub.append({'subject':int(s),'raw_label':int(c),'class_name':{0:'Correct',1:'Error-1',2:'Error-2'}[int(c)],'n_trials':len(g),'recall':float((g.pred_wrong==(c!=0)).mean()),'mean_p_wrong':g.p_wrong.mean()})
pd.DataFrame(sub).to_csv(OUT/'subject_class_diagnostics.csv',index=False)
# temporal thirds: reproducible order within each trial based on sorted segment_index. This is diagnostic only, not validated physiological phase.
d=d.sort_values(['trial_key','segment_index']).copy(); d['rank_in_trial']=d.groupby('trial_key').cumcount(); d['n_in_trial']=d.groupby('trial_key')['segment_index'].transform('size'); d['temporal_third']=pd.cut((d.rank_in_trial+0.5)/d.n_in_trial,bins=[0,1/3,2/3,1],labels=['early','middle','late'],include_lowest=True); d['segment_pred_wrong']=d.wrong_pred; d['segment_is_wrong']=(d.raw_label!=0).astype(int); d['segment_right']=(d.segment_pred_wrong==d.segment_is_wrong)
# For each raw error class, report probability of being missed by temporal third.
tmp=d.groupby(['raw_label','temporal_third'],observed=True).agg(n=('raw_label','size'),segment_accuracy=('segment_right','mean'),wrong_recall=('segment_pred_wrong','mean'),mean_p_wrong=('p_wrong','mean')).reset_index(); tmp['class_name']=tmp.raw_label.map({0:'Correct',1:'Error-1',2:'Error-2'}); tmp.to_csv(OUT/'temporal_thirds_segment_diagnostics.csv',index=False)
# aggregate subject variability for Error-1
v=tr[tr.raw_label==1].groupby('subject').agg(n_trials=('raw_label','size'),recall=('pred_wrong','mean'),mean_p_wrong=('p_wrong','mean')).reset_index(); v.to_csv(OUT/'error1_subject_variability.csv',index=False)
json.dump({'source':str(IN),'n_windows':len(d),'n_trials':len(tr),'note':'Temporal thirds are order-based thirds within each trial, not physiological descent/bottom/ascent. Subject analysis is diagnostic; no personalization or adaptive normalization is trained.'},open(OUT/'manifest.json','w'),indent=2)
print(direction.to_string(index=False)); print(wrong_correct.to_string(index=False)); print(tmp.to_string(index=False)); print('cm',confusion_matrix(tr.true_wrong,tr.pred_wrong).tolist(),flush=True)
