from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

path = Path(sys.argv[1]) if len(sys.argv)>1 else Path('trials/all_putts_pipeline copy(1).xlsx')
d = pd.read_excel(path) if path.suffix.lower()=='.xlsx' else pd.read_csv(path)
d = d[d.trial.astype(str).str.fullmatch(r'putt_\d+')].copy()
p='preimpact_peak_gyro_deg_s'; m='mean_forward_gyro_deg_s'; b='backswing_axis_excursion_deg'; a='accel_variation_rms_g'
d['peak_squared']=d[p]**2
cols=[p,m,b,a,'ball_distance_cm','Actual ball distance']
d[cols]=d[cols].apply(pd.to_numeric,errors='coerce')
d=d.dropna(subset=cols).reset_index(drop=True)
y=d.ball_distance_cm.to_numpy(); physical=d['Actual ball distance'].to_numpy()
models={'M0 baseline':[], 'M1 peak gyro':[p], 'M2 mean forward gyro':[m], 'M3 quadratic peak':[p,'peak_squared'], 'M4 peak + backswing':[p,b], 'M5 three features':[p,m,a]}
results=[]; predictions=d[['trial','ball_distance_cm','Actual ball distance']].copy(); equations={}
for name, features in models.items():
    X=d[features].to_numpy() if features else np.zeros((len(d),1))
    model=LinearRegression() if features else DummyRegressor(strategy='mean')
    pred=cross_val_predict(model,X,y,cv=LeaveOneOut())
    model.fit(X,y)
    equations[name]=str(model.intercept_)+' '+ ' '.join(f'{c:+.6g} * {f}' for c,f in zip(model.coef_,features)) if features else str(model.constant_.ravel()[0])
    predictions[name]=pred
    results.append(dict(model=name,MAE_video=mean_absolute_error(y,pred),RMSE_video=np.sqrt(mean_squared_error(y,pred)),R2_video=r2_score(y,pred),MAE_physical=mean_absolute_error(physical,pred)))
r=pd.DataFrame(results).sort_values('MAE_video'); print('Trials:',len(d)); print(r.to_string(index=False)); print('Video vs physical MAE:',mean_absolute_error(physical,y)); print('Equations (full-data fits):',equations)
out=path.parent/'prediction_results'; out.mkdir(exist_ok=True)
r.to_csv(out/'model_comparison.csv',index=False); predictions.to_csv(out/'trial_predictions.csv',index=False)
(out/'equations.txt').write_text('\n'.join(f'{k}: {v}' for k,v in equations.items()))
best=r.iloc[0].model
for target,label in [(y,'video'),(physical,'physical')]:
    fig,ax=plt.subplots(figsize=(6,5)); pred=predictions[best]; lo=min(target.min(),pred.min()); hi=max(target.max(),pred.max()); ax.scatter(target,pred); ax.plot([lo,hi],[lo,hi],'--',color='gray'); ax.set(xlabel=f'{label.title()} measured distance (cm)',ylabel='Held-out predicted distance (cm)',title=best+' | leave-one-out'); ax.set_aspect('equal',adjustable='box'); fig.tight_layout(); fig.savefig(out/f'prediction_vs_{label}.png',dpi=180); plt.close(fig)
print('Saved to',out)
