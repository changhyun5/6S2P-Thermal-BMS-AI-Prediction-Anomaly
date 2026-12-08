"""Peer-review experiments. Keep original 03_main.py and 04_additional_experiment.py.
Run in PythonProject30. All anomaly events are digital simulations, not real faults.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, importlib.util, json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parent
SEEDS=[42,7,100,123,2026]
H=[10,20,40,100]
SPECS={'ROI_Residual':list(range(8,20)), 'Fusion_Residual':list(range(20)), 'Extra_Residual':list(range(28))}
NAMES=['Persistence',*SPECS]
MODES=['All','Charge','Discharge','Rest']

def load_core():
    s=importlib.util.spec_from_file_location('ablation04',ROOT/'04_additional_experiment.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m.load_core()
def save(out,n):
    plt.tight_layout(); plt.savefig(out/(n+'.png'),dpi=300,bbox_inches='tight'); plt.close()
def fit(c,n,seed,data,sy,dev,a):
    c.SEED=seed; cols=SPECS[n]
    r,state,_=c.fit(n,'GRU',cols,64,1,True,data,sy,dev,a)
    m=c.Model('GRU',len(cols),64,1,True).to(dev); m.load_state_dict(state); m.eval(); return m,r

def predict(c,m,v,n,sy,dev,a):
    return sy.inverse_transform(v[2]) if m is None else c.predict(m,c.loader(v,SPECS[n],a.batch),dev,sy)

def score(c,d,data,sy,dev,a,seed,h,m,n):
    rows=[]
    for split in ['val','test']:
        v=data[split]; y=sy.inverse_transform(v[1]); p=predict(c,m,v,n,sy,dev,a); modes=d.Mode.iloc[v[3]].to_numpy()
        for mode in MODES:
            mask=np.ones(len(y),bool) if mode=='All' else modes==mode
            if mask.any(): rows.append(dict(Seed=seed,Horizon_s=3*h,Model=n,Split=split,Mode=mode,Windows=int(mask.sum()),**c.metrics(y[mask],p[mask])))
    return rows

def summarize(rows,out):
    r=pd.DataFrame(rows); r.to_csv(out/'metrics_by_seed.csv',index=False)
    s=r.groupby(['Horizon_s','Model','Split','Mode'],sort=False).agg(Seeds=('Seed','nunique'),Windows=('Windows','first'),MAE_mean=('MAE','mean'),MAE_sd=('MAE','std'),MSE_mean=('MSE','mean'),MSE_sd=('MSE','std'),RMSE_mean=('RMSE','mean'),RMSE_sd=('RMSE','std')).reset_index(); s.to_csv(out/'summary.csv',index=False)
    p=r.pivot(index=['Seed','Horizon_s','Split','Mode'],columns='Model',values='RMSE').reset_index()
    for n in SPECS: p[n+'_vs_Persistence_pct']=100*(p.Persistence-p[n])/p.Persistence.replace(0,np.nan)
    p['BMS_effect_pct']=100*(p.ROI_Residual-p.Fusion_Residual)/p.ROI_Residual.replace(0,np.nan)
    p['Extra_vs_ROI_pct']=100*(p.ROI_Residual-p.Extra_Residual)/p.ROI_Residual.replace(0,np.nan)
    p.to_csv(out/'paired_effects.csv',index=False)
    p.groupby(['Horizon_s','Split','Mode'])[[k for k in p if k.endswith('_pct')]].agg(['mean','std']).to_csv(out/'effect_summary.csv')
    return r,s,p

def q1(c,d,data,sy,dev,a,out,seeds):
    out.mkdir(exist_ok=True,parents=True); rows=[]; fits=[]; model42=None
    for seed in seeds:
        rows+=score(c,d,data,sy,dev,a,seed,10,None,'Persistence')
        for n in SPECS:
            print(f'[Q1] Seed {seed}: {n}',flush=True); m,r=fit(c,n,seed,data,sy,dev,a); fits.append(dict(Seed=seed,**r)); rows+=score(c,d,data,sy,dev,a,seed,10,m,n)
            if seed==42 and n=='ROI_Residual': model42=m
        pd.DataFrame(rows).to_csv(out/'metrics_by_seed.csv',index=False)
    r,s,p=summarize(rows,out); pd.DataFrame(fits).to_csv(out/'fit_summary.csv',index=False)
    v=r[(r.Split=='val')&(r.Mode=='All')].pivot(index='Seed',columns='Model',values='MSE'); v['Winner']=v[NAMES].idxmin(axis=1); v['Extra_minus_ROI_MSE']=v.Extra_Residual-v.ROI_Residual; v.to_csv(out/'validation_winners.csv')
    w=[]
    for split in ['val','test']:
        z=p[(p.Split==split)&(p.Mode=='All')]
        for n in SPECS:
            delta=z[n]-z.Persistence; w.append(dict(Split=split,Model=n,Beats_Persistence=int((delta<0).sum()),Seeds=len(z),Paired_RMSE_delta_mean=delta.mean(),Paired_RMSE_delta_sd=delta.std()))
        z=s[(s.Split==split)&(s.Mode=='All')].set_index('Model').reindex(NAMES)
        plt.figure(figsize=(8,4)); plt.bar(range(4),z.RMSE_mean,yerr=z.RMSE_sd.fillna(0),capsize=5); plt.xticks(range(4),['Persistence','ROI residual','Fusion residual','Extra residual']); plt.ylabel('RMSE (°C)'); plt.title(f'{split.upper()} | mean ± sample SD ({len(seeds)} seeds)'); save(out,split+'_mean_sd')
    pd.DataFrame(w).to_csv(out/'win_counts.csv',index=False); print(s[s.Mode=='All'].to_string(index=False),flush=True); print(v.to_string(),flush=True); return model42

def matched(c,d,sy,h,stride):
    # Fixed original row split; same target rows at all horizons (including train).
    x=StandardScaler().fit(d.loc[d.Split=='train',c.COLS]).transform(d[c.COLS]).astype('float32'); y=sy.transform(d[c.ROI]).astype('float32'); data={}
    for split in ['train','val','test']:
        xx,yy,last,targets,origins=[],[],[],[],[]
        for _,g in d[d.Split==split].groupby('Run_ID',sort=False):
            ix=g.index.to_numpy()
            for k in range(c.SEQ-1+max(H),len(ix),stride if split=='train' else 1):
                t,o,start=ix[k],ix[k-h],ix[k-h-c.SEQ+1]; xx.append(x[start:o+1]); yy.append(y[t]); last.append(y[o]); targets.append(t); origins.append(o)
        if not targets: raise ValueError('No common windows: '+split)
        data[split]=tuple(np.asarray(v,dtype='float32' if i<3 else 'int64') for i,v in enumerate([xx,yy,last,targets,origins]))
    return data

def q2(c,d,sy,dev,a,out,seeds):
    out.mkdir(exist_ok=True,parents=True); rows=[]; counts=[]; ref=None
    for h in H:
        data=matched(c,d,sy,h,a.stride)
        if ref is None: ref={s:v[3].copy() for s,v in data.items()}
        assert all(np.array_equal(ref[s],v[3]) for s,v in data.items())
        for s,v in data.items():
            for mode,num in d.Mode.iloc[v[3]].value_counts().items(): counts.append(dict(Horizon_s=h*3,Split=s,Mode=mode,Windows=num))
        for seed in seeds:
            rows+=score(c,d,data,sy,dev,a,seed,h,None,'Persistence')
            for n in SPECS:
                print(f'[Q2] {3*h}s seed={seed}: {n}',flush=True); m,_=fit(c,n,seed,data,sy,dev,a); rows+=score(c,d,data,sy,dev,a,seed,h,m,n)
            pd.DataFrame(rows).to_csv(out/'metrics_by_seed.csv',index=False)
    pd.DataFrame(counts).to_csv(out/'matched_window_counts.csv',index=False); r,s,p=summarize(rows,out)
    for split in ['val','test']:
        for mode in ['All','Discharge']:
            plt.figure(figsize=(8,4.5))
            for n in NAMES:
                z=s[(s.Model==n)&(s.Split==split)&(s.Mode==mode)].sort_values('Horizon_s'); plt.errorbar(z.Horizon_s,z.RMSE_mean,yerr=z.RMSE_sd.fillna(0),marker='o',capsize=3,label=n)
            plt.xticks([30,60,120,300]); plt.xlabel('Horizon (seconds, nominal)'); plt.ylabel('RMSE (°C)'); plt.title(f'{split.upper()} | {mode} | matched targets'); plt.legend(fontsize=8); save(out,f'{split}_{mode.lower()}_rmse')
    for mode in ['All','Discharge']:
        plt.figure(figsize=(8,4.5)); z=p[(p.Split=='test')&(p.Mode==mode)].groupby('Horizon_s')
        for col,label in [('ROI_Residual_vs_Persistence_pct','ROI vs Persistence'),('BMS_effect_pct','Fusion vs ROI'),('Extra_vs_ROI_pct','Extra vs ROI')]:
            v=z[col].agg(['mean','std']); plt.errorbar(v.index,v['mean'],yerr=v['std'].fillna(0),marker='o',capsize=3,label=label)
        plt.axhline(0,ls='--',c='gray'); plt.xticks([30,60,120,300]); plt.xlabel('Horizon (s)'); plt.ylabel('RMSE reduction (%)'); plt.title('TEST | '+mode); plt.legend(fontsize=8); save(out,'test_'+mode.lower()+'_improvement')
    print(s[(s.Split=='test')&s.Mode.isin(['All','Discharge'])].to_string(index=False),flush=True)

def alarm(exceeds,ids,modes):
    out=np.zeros_like(exceeds,dtype=bool); streak=np.zeros(exceeds.shape[1],int)
    for i in range(len(ids)):
        if i==0 or ids[i]!=ids[i-1]+1 or modes[i]!=modes[i-1]: streak[:]=0
        streak=np.where(exceeds[i],streak+1,0); out[i]=streak>=3
    return out

def q3(c,d,data,sy,dev,a,out,model):
    out.mkdir(exist_ok=True,parents=True)
    if model is None: model,_=fit(c,'ROI_Residual',42,data,sy,dev,a)
    v,t=data['val'],data['test']; ids=t[3]; modes=d.Mode.iloc[ids].to_numpy(); vm=d.Mode.iloc[v[3]].to_numpy(); actual=sy.inverse_transform(t[1]); va=sy.inverse_transform(v[1]); cols=SPECS['ROI_Residual']
    names=['Persistence','ROI_Residual']; normal={}; thresholds={}; clean={}; nr=[]; tr=[]
    for n in names:
        m=None if n=='Persistence' else model; e=va-predict(c,m,v,n,sy,dev,a); normal[n]=predict(c,m,t,n,sy,dev,a)
        for kind in ['Pooled','Mode_ROI']:
            th={}
            for mode in MODES[1:]:
                g=e[vm==mode]; z=np.full(12,np.quantile(e,.99)) if kind=='Pooled' else np.quantile(g if len(g)>=50 else e,.99,axis=0); th[mode]=z
                for j,val in enumerate(z): tr.append(dict(Model=n,Threshold=kind,Mode=mode,ROI_ID=j+1,Threshold_C=val,Validation_windows=len(g),Fallback=kind=='Mode_ROI' and len(g)<50))
            thresholds[n,kind]=th; aa=alarm(actual-normal[n]>np.vstack([th[m] for m in modes]),ids,modes); clean[n,kind]=aa
            for mode in MODES:
                mask=np.ones(len(ids),bool) if mode=='All' else modes==mode
                nr.append(dict(Model=n,Threshold=kind,Mode=mode,Windows=int(mask.sum()),ROI_sample_FPR_pct=100*aa[mask].mean(),Any_ROI_time_FPR_pct=100*aa[mask].any(1).mean()))
    pd.DataFrame(nr).to_csv(out/'normal_false_alarms.csv',index=False); pd.DataFrame(tr).to_csv(out/'validation_thresholds.csv',index=False)
    # Two independent replay start positions per mode; each event lasts 100 records (nominal 5 min).
    groups=np.cumsum(np.r_[True,(modes[1:]!=modes[:-1])|(ids[1:]!=ids[:-1]+1)]); starts=[]; duration=100
    for mode in MODES[1:]:
        options=[]
        for g in np.unique(groups[modes==mode]):
            p=np.flatnonzero(groups==g)
            if len(p)>=duration+10:
                lo,hi=p[0]+10,p[-1]-duration+1; options.append(lo)
                if hi-lo>=duration: options.append(hi)
        if len(options)>2: options=[options[0],options[-1]]
        starts.extend((mode,k+1,p) for k,p in enumerate(options))
    pd.DataFrame([dict(Mode=m,Case=k,Onset=str(d.Timestamp.iloc[ids[p]])) for m,k,p in starts]).to_csv(out/'scenario_positions.csv',index=False)
    rows=[]; traces=[]
    for mode,case,pos in starts:
        ix=np.arange(pos-10,pos+duration); ti=ids[ix]; ori=t[4][ix]; onset=ids[pos]; md=modes[ix]; history=ori[:,None]-np.arange(c.SEQ-1,-1,-1)[None,:]
        for j in range(12):
            for shape in ['Step','Ramp']:
                def inject(z):
                    delta=z-onset; return np.where(delta>=0,2. if shape=='Step' else 2*np.minimum((delta+1)/duration,1),0.)
                x=t[0][ix][:,:,cols].copy(); x[:,:,j]+=inject(history)/sy.scale_[j]; y=actual[ix].copy(); y[:,j]+=inject(ti)
                with torch.no_grad(): pm=sy.inverse_transform(model(torch.from_numpy(x).to(dev)).cpu().numpy())
                pp=normal['Persistence'][ix].copy(); pp[:,j]+=inject(ori)
                for n,pred in [('Persistence',pp),('ROI_Residual',pm)]:
                    for kind in ['Pooled','Mode_ROI']:
                        th=np.vstack([thresholds[n,kind][m] for m in md]); e=y-pred; aa=alarm(e>th,ti,md); cl=clean[n,kind][ix]; event=aa[10:,j]; net=event&~cl[10:,j]
                        def delay(z):
                            q=np.flatnonzero(z); return (d.Timestamp.iloc[ti[10+q[0]]]-d.Timestamp.iloc[onset]).total_seconds() if len(q) else np.nan
                        oth=np.delete(aa[10:]&~cl[10:],j,axis=1)
                        rows.append(dict(Model=n,Threshold=kind,Mode=mode,Case=case,ROI_ID=j+1,Shape=shape,Detected=event.any(),Injection_only_detected=net.any(),Delay_s=delay(event),Injection_only_delay_s=delay(net),Clean_event_alarm=cl[10:,j].any(),Other_ROI_new_alarm_pct=100*oth.mean()))
                        if mode=='Discharge' and case==1 and j==7 and n=='ROI_Residual' and kind=='Mode_ROI':
                            for i,z in enumerate(ti): traces.append(dict(Shape=shape,Elapsed_s=(d.Timestamp.iloc[z]-d.Timestamp.iloc[onset]).total_seconds(),Observed=y[i,j],Predicted=pred[i,j],Clean=actual[ix[i],j],Residual=e[i,j],Threshold=th[i,j],Alarm=aa[i,j]))
    r=pd.DataFrame(rows); r.to_csv(out/'synthetic_event_results.csv',index=False)
    s=r.groupby(['Model','Threshold','Shape','Mode']).agg(Events=('Detected','size'),Detection_pct=('Detected',lambda x:100*x.mean()),Injection_only_detection_pct=('Injection_only_detected',lambda x:100*x.mean()),Median_delay_s_detected=('Delay_s','median'),Median_injection_only_delay_s=('Injection_only_delay_s','median'),Clean_event_alarm_pct=('Clean_event_alarm',lambda x:100*x.mean()),Other_ROI_new_alarm_pct=('Other_ROI_new_alarm_pct','mean')).reset_index(); s.to_csv(out/'synthetic_event_summary.csv',index=False)
    z=pd.DataFrame(traces); z.to_csv(out/'example_ID08_replay.csv',index=False)
    if len(z):
        fig,axs=plt.subplots(2,2,figsize=(11,6),sharex='col')
        for j,shape in enumerate(['Step','Ramp']):
            g=z[z.Shape==shape]; ax=axs[0,j]; ax.plot(g.Elapsed_s,g.Observed,label='Injected observed'); ax.plot(g.Elapsed_s,g.Predicted,label='Rolling prediction'); ax.plot(g.Elapsed_s,g.Clean,ls=':',label='Original'); ax.set_title(shape+' | ID08 discharge'); ax.set_ylabel('ROI (°C)'); ax.legend(fontsize=7)
            ax=axs[1,j]; ax.plot(g.Elapsed_s,g.Residual,label='Residual'); ax.plot(g.Elapsed_s,g.Threshold,ls='--',label='Threshold'); ax.scatter(g.Elapsed_s[g.Alarm],g.Residual[g.Alarm],s=10,label='Alarm'); ax.axvline(0,ls=':',c='gray'); ax.set_xlabel('Seconds since onset'); ax.set_ylabel('Residual (°C)'); ax.legend(fontsize=7)
        save(out,'synthetic_ID08_step_ramp')
    z=s[(s.Model=='ROI_Residual')&(s.Threshold=='Mode_ROI')]; plt.figure(figsize=(7,4)); xx=np.arange(3)
    for j,shape in enumerate(['Step','Ramp']): plt.bar(xx+(j-.5)*.32,z[z.Shape==shape].set_index('Mode').reindex(MODES[1:]).Injection_only_detection_pct,.32,label=shape)
    plt.xticks(xx,MODES[1:]); plt.ylim(0,105); plt.ylabel('Injection-only event detection (%)'); plt.legend(); save(out,'synthetic_detection_by_mode')
    z=pd.DataFrame(nr); z=z[z.Model=='ROI_Residual']; plt.figure(figsize=(7,4)); xx=np.arange(4)
    for j,k in enumerate(['Pooled','Mode_ROI']): plt.bar(xx+(j-.5)*.32,z[z.Threshold==k].set_index('Mode').reindex(MODES).Any_ROI_time_FPR_pct,.32,label=k)
    plt.xticks(xx,MODES); plt.ylabel('Nominal replay: any ROI alarm (%)'); plt.legend(); save(out,'normal_false_alarm_by_mode'); print(s.to_string(index=False),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,default=ROOT/'processed_data'/'fusion_ready.csv'); p.add_argument('--output',type=Path,default=ROOT/'review_results'); p.add_argument('--sections',nargs='+',choices=['q1','q2','q3'],default=['q1','q2','q3']); p.add_argument('--threads',type=int,default=2); p.add_argument('--smoke',action='store_true'); args=p.parse_args()
    out=args.output/'SMOKE_ONLY' if args.smoke else args.output; out.mkdir(parents=True,exist_ok=True); a=SimpleNamespace(batch=128,patience=5,epochs=1 if args.smoke else 25,stride=2); torch.set_num_threads(args.threads); dev=torch.device('cpu'); c=load_core(); d,data,sy=c.prepare(args.input,out,a.stride)
    assert {s:len(v[1]) for s,v in data.items()}=={'train':1926,'val':759,'test':4558},'Original split changed'
    old=ROOT/'ai_results'/'split_assignment.csv'
    if old.exists(): assert pd.read_csv(old).equals(pd.read_csv(out/'split_assignment.csv')),'Original split assignment differs'
    (out/'experiment_config.json').write_text(json.dumps(dict(smoke=args.smoke,seed_q1=[42] if args.smoke else SEEDS,seed_q2=[42] if args.smoke else [42,123,2026],horizons_s=[30,60,120,300],split='original 03; Q2 common targets',q3='digital 2C step/ramp, 100 samples; positive residual validation q99; 3 consecutive',sections=args.sections),indent=2))
    m=q1(c,d,data,sy,dev,a,out/'Q1_seed',[42] if args.smoke else SEEDS) if 'q1' in args.sections else None
    if 'q2' in args.sections: q2(c,d,sy,dev,a,out/'Q2_horizon',[42] if args.smoke else [42,123,2026])
    if 'q3' in args.sections: q3(c,d,data,sy,dev,a,out/'Q3_synthetic_anomaly',m)
    print('Finished:',out.resolve(),'smoke=',args.smoke,flush=True)
if __name__=='__main__': main()
