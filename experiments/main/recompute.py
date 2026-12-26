"""Пересчёт по сохранённым прогнозам. Запуск python recompute.py. Нужны pandas и numpy."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parent
dst=root/'recalculated'
dst.mkdir(exist_ok=True)
m=['yolo26n','rf_detr_nano','qwen3_vl_2b']
d=pd.read_csv(root/'metadata.csv').merge(pd.read_csv(root/'predictions.csv')[['image_id']+m],on='image_id',validate='one_to_one')
assert len(d)==600 and not d.isna().any().any()
e=d[m].sub(d['count'],axis=0)
a=e.eq(0)
v=d.view_type
scores=[]
for g in ['overall','view_type','target_label','count']:
 for val,f in ([('all',d)] if g=='overall' else d.groupby(g)):
  for name in m:
   err=f[name]-f['count']
   scores.append([g,val,name,len(f),(err==0).sum(),100*(err==0).mean(),err.abs().mean(),np.sqrt((err**2).mean())])
met=pd.DataFrame(scores,columns=['group','value','model','n','correct','accuracy_pct','MAE','RMSE'])
print(met.head(12).to_string(index=False))
met.to_csv(dst/'metrics.csv',index=False,encoding='utf-8-sig')
d.to_csv(dst/'predictions.csv',index=False,encoding='utf-8-sig')
std=a.groupby([v,d.target_label]).mean().mul(d.groupby('target_label').size()*100/len(d),axis=0).groupby(level=0).sum()
std.to_csv(dst/'class_standardized.csv',encoding='utf-8-sig')
V=['side','angled','top']
vn=['Спереди','Под углом','Сверху']
rng=np.random.default_rng(42)
S=pd.factorize(d.scene_id)[0]
n=len(set(S))
W=rng.multinomial(n,np.ones(n)/n,size=5000).astype(float)
def boot(mask):
 t=W@np.bincount(S,weights=mask)
 return (W@np.stack([np.bincount(S,weights=mask*a[k]) for k in m],axis=1))/t[:,None]*100
raw=a.groupby(v).mean().loc[V]*100
B=[boot(v==k) for k in V]
diff=[]
for i,j in [(1,0),(2,0),(2,1)]:
 lo,hi=np.percentile(B[i]-B[j],[2.5,97.5],axis=0)
 diff.append([vn[i]+' − '+vn[j]]+[f'{x:+.1f} [{l:+.1f}, {h:+.1f}]' for x,l,h in zip(raw.iloc[i]-raw.iloc[j],lo,hi)])
pd.DataFrame(diff,columns=['contrast']+m).to_csv(dst/'intervals.csv',index=False,encoding='utf-8-sig')

# Насколько сильнее меняется доля верных ответов у каждого детектора,
# чем у Qwen3-VL? В каждом повторе всем моделям соответствуют одни и те же сцены.
comparisons = []
for i,j in [(1,0),(2,0),(2,1)]:
    change = raw.iloc[i] - raw.iloc[j]
    replicates = B[i] - B[j]
    for k in (0,1):
        gap = replicates[:,k] - replicates[:,2]
        low, high = np.percentile(gap, [2.5,97.5])
        comparisons.append([vn[i]+' − '+vn[j],m[k],m[2],change.iloc[k],
                            change.iloc[2],change.iloc[k]-change.iloc[2], low,high])
contrasts = pd.DataFrame(comparisons,columns=['views','detector','reference',
                         'detector_change_pp','reference_change_pp','difference_pp',
                         'ci95_low_pp','ci95_high_pp'])
contrasts.to_csv(dst/'viewpoint_contrasts.csv',index=False,encoding='utf-8-sig')
print(contrasts.round(2).to_string(index=False))
