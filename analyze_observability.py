import os
from pathlib import Path
import numpy as np, pandas as pd, json
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
ROOT=Path(os.environ.get('SQUAT_ROOT','squat_experiments')).expanduser()
if not ROOT.exists():
    raise SystemExit(f'Experiment artifacts not found at {ROOT}. Set SQUAT_ROOT to the directory that holds reference_latest/ and results/.')
OUT=ROOT/'results/observability'; OUT.mkdir(parents=True,exist_ok=True)
pred=pd.read_csv(ROOT/'package/squat_v2_results/outer_predictions.csv')
# Correct official ID mapping from KneE-PAD article: IDs 1-4 right, 5-8 left.
muscles=['rectus_femoris','hamstrings','tibialis_anterior','gastrocnemius']
sides=['R']*4+['L']*4
# raw squat windows only; indices in prediction artifact refer to full official segmentation.
I=np.memmap(ROOT/'deep_data/imu_official.dat',dtype='float32',mode='r',shape=(4831,48,593))
Y=np.load(ROOT/'deep_data/labels.npy'); T=np.load(ROOT/'deep_data/trial_ids.npy',allow_pickle=True)
# feature extraction per segment: accel xyz, gyro xyz; magnitude, range, min, max, mean, std, RMS, temporal activity.
def feats(a):
 out={}
 for s in range(8):
  base=s*6; name=f'{sides[s]}_{muscles[s%4]}_s{s+1}'
  acc=a[base:base+3]; gyr=a[base+3:base+6]
  for typ,x in [('acc',acc),('gyro',gyr)]:
   for k,z in [('x',x[0]),('y',x[1]),('z',x[2])]:
    out[f'{name}_{typ}_{k}_mean']=float(z.mean()); out[f'{name}_{typ}_{k}_min']=float(z.min()); out[f'{name}_{typ}_{k}_max']=float(z.max()); out[f'{name}_{typ}_{k}_range']=float(z.max()-z.min()); out[f'{name}_{typ}_{k}_std']=float(z.std())
   mag=np.sqrt((x*x).sum(0)); out[f'{name}_{typ}_mag_mean']=float(mag.mean()); out[f'{name}_{typ}_mag_range']=float(mag.max()-mag.min()); out[f'{name}_{typ}_mag_std']=float(mag.std())
  # finite difference temporal feature on acceleration magnitude
  mag=np.sqrt((acc*acc).sum(0)); out[f'{name}_acc_mag_d1_rms']=float(np.sqrt(np.mean(np.diff(mag)**2)))
 return out
rows=[]
for _,r in pred.iterrows():
 j=int(r.segment_index); d=feats(np.asarray(I[j])); d.update(fold=int(r.fold),segment_index=j,trial_id=r.trial_id,raw_label=int(r.raw_label)); rows.append(d)
seg=pd.DataFrame(rows); feature_cols=[c for c in seg.columns if c not in ['fold','segment_index','trial_id','raw_label']]
# trial-level aggregation to avoid treating overlapping windows as independent observations
tr=seg.groupby(['fold','trial_id'],as_index=False)[feature_cols].mean(); labs=seg.groupby(['fold','trial_id'],as_index=False).raw_label.first(); tr=tr.merge(labs,on=['fold','trial_id']); tr.to_csv(OUT/'trial_features.csv',index=False)
# Baseline three-class and binary pair metrics from the original probability artifact.
def trial_predictions(g):
 q=g.groupby(['fold','trial_id'],as_index=False)[['p_correct','p_error1','p_error2']].mean(); lab=g.groupby(['fold','trial_id'],as_index=False).raw_label.first(); q=q.merge(lab,on=['fold','trial_id']); q['pred3']=q[['p_correct','p_error1','p_error2']].values.argmax(1); return q
q=trial_predictions(pred)
metric_rows=[]
for fi,g in q.groupby('fold'):
 for name,mask,cols in [('C_vs_E1',g.raw_label.isin([0,1]),['p_correct','p_error1']),('C_vs_E2',g.raw_label.isin([0,2]),['p_correct','p_error2']),('three_class',g.raw_label.isin([0,1,2]),['p_correct','p_error1','p_error2'])]:
  z=g[mask].copy(); y=z.raw_label.values; pp=z[cols].values.argmax(1); col_to_class={'p_correct':0,'p_error1':1,'p_error2':2}; mapped=np.array([col_to_class[cols[x]] for x in pp])
  metric_rows.append({'fold':int(fi),'comparison':name,'accuracy':accuracy_score(y,mapped),'balanced_accuracy':balanced_accuracy_score(y,mapped),'macro_f1':f1_score(y,mapped,labels=sorted(np.unique(y)),average='macro'),'error1_recall':recall_score(y,mapped,labels=[1],average=None,zero_division=0)[0] if 1 in y else np.nan,'error2_recall':recall_score(y,mapped,labels=[2],average=None,zero_division=0)[0] if 2 in y else np.nan})
metrics=pd.DataFrame(metric_rows); metrics.to_csv(OUT/'baseline_pair_metrics_fold.csv',index=False)
# Feature distributions and independent trial-level tests. Mann-Whitney is used because classes are not naturally paired.
stat=[]
for c in feature_cols:
 for pair in [(0,1),(0,2)]:
  a=tr.loc[tr.raw_label==pair[0],c].dropna(); b=tr.loc[tr.raw_label==pair[1],c].dropna()
  u,p=mannwhitneyu(a,b,alternative='two-sided'); auc=roc_auc_score(np.r_[np.zeros(len(a)),np.ones(len(b))],np.r_[a,b]); auc=max(auc,1-auc)
  stat.append({'feature':c,'comparison':f'C_vs_E{pair[1]}','n_correct':len(a),f'n_error{pair[1]}':len(b),'median_correct':a.median(),f'median_error{pair[1]}':b.median(),'mannwhitney_u':u,'p_value':p,'auc_abs':auc,'median_abs_diff':abs(a.median()-b.median())})
stats=pd.DataFrame(stat); stats['q_bh']=np.nan
for comp,gidx in stats.groupby('comparison').groups.items():
 p=stats.loc[gidx,'p_value'].values; order=np.argsort(p); q=np.empty(len(p)); q[order]=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]; stats.loc[gidx,'q_bh']=np.clip(q,0,1)
stats.to_csv(OUT/'feature_tests_trial_level.csv',index=False)
# Sensor placement rank: best single sensor by maximum absolute AUC over its features for C vs E1.
srank=[]
for s in range(8):
 prefix=f'{sides[s]}_{muscles[s%4]}_s{s+1}_'; z=stats[(stats.comparison=='C_vs_E1') & stats.feature.str.startswith(prefix)]; srank.append({'sensor_id':s+1,'side':sides[s],'muscle':muscles[s%4],'max_auc_abs':z.auc_abs.max(),'n_q_bh_lt_005':int((z.q_bh<.05).sum()),'best_feature':z.loc[z.auc_abs.idxmax(),'feature']})
srank=pd.DataFrame(srank).sort_values(['max_auc_abs','n_q_bh_lt_005'],ascending=False); srank.to_csv(OUT/'sensor_placement_rank_C_vs_E1.csv',index=False)
# Bilateral symmetry feature ablation using trial-level logistic regression and the same fold IDs.
# Pair corresponding muscles: R sensor 1-4 vs L sensor 5-8. Absolute difference and log-ratio are computed from trial means.
base_cols=[c for c in feature_cols if '_s' in c]
sym={}
for m in muscles:
 for typ in ['acc','gyro']:
  for ax in ['x','y','z','mag_mean','mag_range','mag_std']:
   rc=f'R_{m}_s{muscles.index(m)+1}_{typ}_{ax}'; lc=f'L_{m}_s{muscles.index(m)+5}_{typ}_{ax}'
   if rc in tr and lc in tr: sym[f'sym_{m}_{typ}_{ax}_absdiff']=(tr[rc]-tr[lc]).abs(); sym[f'sym_{m}_{typ}_{ax}_ratio']=np.log((tr[rc].abs()+1e-6)/(tr[lc].abs()+1e-6))
symdf=pd.DataFrame(sym); sym_cols=list(symdf.columns); aug=pd.concat([tr.reset_index(drop=True),symdf],axis=1)
rows=[]
for setting,cols in [('base',base_cols),('base_plus_symmetry',base_cols+sym_cols)]:
 for fi in sorted(aug.fold.unique()):
  train=aug.fold!=fi; test=aug.fold==fi; yy=train.astype(bool)
  for pair in [(0,1),(0,2)]:
   trn=train & aug.raw_label.isin(pair); tst=test & aug.raw_label.isin(pair); X=aug[cols].replace([np.inf,-np.inf],np.nan).fillna(0); clf=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,class_weight='balanced',random_state=2026)); clf.fit(X.loc[trn],aug.loc[trn,'raw_label']); pp=clf.predict(X.loc[tst]); yt=aug.loc[tst,'raw_label']; rows.append({'setting':setting,'fold':int(fi),'comparison':f'C_vs_E{pair[1]}','accuracy':accuracy_score(yt,pp),'balanced_accuracy':balanced_accuracy_score(yt,pp),'macro_f1':f1_score(yt,pp,average='macro')})
ab=pd.DataFrame(rows); ab.to_csv(OUT/'symmetry_ablation_fold.csv',index=False)
# plots
plt.style.use('seaborn-v0_8-whitegrid')
fig,axs=plt.subplots(1,2,figsize=(12,4))
for k,(pair,title) in enumerate([(1,'Correct vs Error-1'),(2,'Correct vs Error-2')]):
 vals=[tr.loc[tr.raw_label==x,'R_rectus_femoris_s1_acc_mag_mean'].values for x in [0,pair]]; axs[k].boxplot(vals,tick_labels=['Correct',f'Error-{pair}']); axs[k].set_title(title); axs[k].set_ylabel('R rectus femoris accelerometer magnitude mean')
fig.tight_layout(); fig.savefig(OUT/'observability_boxplots.png',dpi=180); plt.close(fig)
# summary JSON
json.dump({'n_trials':int(len(tr)),'n_segments':int(len(seg)),'sensor_mapping':{str(i+1):f'{sides[i]} {muscles[i%4]}' for i in range(8)},'note':'Mann-Whitney tests are trial-level independent comparisons; no Wilcoxon used for unpaired classes.'},open(OUT/'analysis_manifest.json','w'),indent=2)
print('done',len(seg),len(tr),len(feature_cols),flush=True)
