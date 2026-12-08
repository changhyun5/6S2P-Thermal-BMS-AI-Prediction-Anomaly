"""Matched GRU sensor-fusion / residual ablation. Keep beside 03_main.py."""
from pathlib import Path
import argparse, importlib.util, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parent

def load_core():
    path = ROOT / '03_main.py'
    if not path.is_file():
        raise FileNotFoundError(f'Original 03_main.py required: {path}')
    spec = importlib.util.spec_from_file_location('original_ai_core', path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    if (core.SEQ, core.HORIZON, core.SEED) != (60, 10, 42):
        raise ValueError('Original sequence/horizon/seed changed.')
    OriginalModel = core.Model
    class MatchedModel(OriginalModel):
        def __init__(self, kind, dim, h, l, residual=False):
            super().__init__(kind, dim, h, l, residual)
            if residual and dim not in (12,20,28):
                raise ValueError('Residual model must contain all ROI inputs.')
            self.roi_start = 0 if dim == 12 else 8
        def forward(self, x):
            z = self.head(self.rnn(x)[0][:,-1,:])
            return z + x[:,-1,self.roi_start:self.roi_start+12] if self.residual else z
    core.Model = MatchedModel
    return core

def plots(out, table, cell, mode, effects, histories, t, truth, preds):
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    short=['Persistence','ROI','Fusion','ROI + Res.','Fusion + Res.','Extra + Res.']
    colors=['#888888','#d99540','#4387c5','#d99540','#4387c5','#399669']
    def save(n):
        plt.tight_layout(); plt.savefig(out/f'{n}.png',dpi=300,bbox_inches='tight'); plt.close()
    for split in ['Val','Test']:
        for metric in ['MAE','MSE','RMSE']:
            plt.figure(figsize=(10,4.8)); vals=table[f'{split}_{metric}'].to_numpy()
            bars=plt.bar(short,vals,color=colors); plt.bar_label(bars,fmt='%.4f',padding=3,fontsize=9)
            plt.ylim(0,max(vals)*1.2); plt.xticks(rotation=15,ha='right'); plt.ylabel(metric+(' (°C²)' if metric=='MSE' else ' (°C)')); plt.title(f'{split}: matched GRU experiments'); plt.grid(axis='y',alpha=.2); save(f'{split.lower()}_{metric.lower()}_comparison')
    plt.figure(figsize=(8,5)); x=np.arange(2); w=.32; a=table.set_index('Model').Test_RMSE
    for j,(label,ns) in enumerate([('Direct',['GRU_ROI','GRU_Fusion']),('Residual',['GRU_ROI_Residual','GRU_Fusion_Residual'])]):
        bars=plt.bar(x+(j-.5)*w,[a[n] for n in ns],w,label=label); plt.bar_label(bars,fmt='%.4f',padding=3)
    plt.axhline(a['Persistence'],ls='--',c='gray',label='Persistence'); plt.xticks(x,['ROI only','BMS + ROI']); plt.ylabel('Test RMSE (°C)'); plt.ylim(0,max(a)*1.2); plt.legend(); save('ablation_2x2')
    focus=['Persistence','GRU_ROI_Residual','GRU_Fusion_Residual','GRU_Fusion_Extra_Residual']; labels=['Persistence','ROI + Res.','Fusion + Res.','Extra + Res.']
    for metric in ['MAE','RMSE']:
        plt.figure(figsize=(10,4.8)); x=np.arange(12); w=.19
        for j,n in enumerate(focus): plt.bar(x+(j-1.5)*w,cell[cell.Model==n].sort_values('ROI_ID')[metric],w,label=labels[j])
        plt.xticks(x,range(1,13)); plt.xlabel('ROI ID'); plt.ylabel(f'Test {metric} (°C)'); plt.legend(ncol=2); save('per_cell_'+metric.lower())
    plt.figure(figsize=(9,5)); modes=['Charge','Discharge','Rest']; x=np.arange(3); w=.19
    for j,n in enumerate(focus): plt.bar(x+(j-1.5)*w,mode[mode.Model==n].set_index('Mode').reindex(modes).RMSE,w,label=labels[j])
    plt.xticks(x,modes); plt.ylabel('Test RMSE (°C)'); plt.legend(); save('per_mode_rmse')
    plt.figure(figsize=(9,5))
    for n,h in histories.items(): plt.plot(h.Epoch,h.Val_MSE,label=n,marker='.' if len(h)==1 else None)
    plt.yscale('log'); plt.xlabel('Epoch'); plt.ylabel('Validation MSE (°C²)'); plt.legend(fontsize=8); save('learning_curves')
    for i in [-1,7,8]:
        plt.figure(figsize=(11,4.3)); f=lambda v:v.mean(1) if i==-1 else v[:,i]
        plt.plot(t,f(truth),label='Actual',c='black',lw=1.7)
        for n,lab in zip(focus,labels): plt.plot(t,f(preds[n]),label=lab,lw=.9,alpha=.85)
        plt.xlabel('Minutes from first test target'); plt.ylabel('ROI temperature (°C)'); plt.title('Mean ROI' if i==-1 else f'ROI {i+1:02d}'); plt.legend(ncol=3,fontsize=8); save('prediction_mean' if i==-1 else f'prediction_ID{i+1:02d}')
    plt.figure(figsize=(10,5.5)); e=effects[effects.Split=='Test']; v=e.RMSE_reduction_pct
    bars=plt.barh(e.Comparison,v,color=['#399669' if n>=0 else '#bd6657' for n in v]); plt.axvline(0,c='black',lw=.8); plt.bar_label(bars,fmt='%.1f%%',padding=4); plt.margins(x=.22); plt.xlabel('Relative RMSE reduction (%)'); save('effect_size_rmse')
    p=cell.pivot(index='ROI_ID',columns='Model',values='RMSE'); v=100*(p.GRU_ROI_Residual-p.GRU_Fusion_Residual)/p.GRU_ROI_Residual.replace(0,np.nan)
    layout=np.array([[6,5,4,3,2,1],[7,8,9,10,11,12]]); z=v.reindex(layout.ravel()).to_numpy().reshape(2,6); lim=max(1,np.nanmax(np.abs(z)))
    plt.figure(figsize=(10,3.8)); plt.imshow(z,cmap='RdBu',vmin=-lim,vmax=lim)
    for r in range(2):
        for c in range(6): plt.text(c,r,f'ID {layout[r,c]}\n{z[r,c]:+.1f}%',ha='center',va='center',bbox=dict(facecolor='white',alpha=.7,edgecolor='none',pad=2))
    plt.xticks([]); plt.yticks([]); plt.colorbar(label='RMSE reduction (%)'); plt.title('Effect of BMS addition to ROI residual model'); save('spatial_fusion_effect')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,default=ROOT/'processed_data'/'fusion_ready.csv'); p.add_argument('--output',type=Path,default=ROOT/'ai_results_additional'); p.add_argument('--threads',type=int,default=2); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    if a.threads<1: p.error('threads must be positive')
    a.batch,a.patience,a.epochs,a.stride=128,5,1 if a.smoke else 25,2
    out=a.output/'SMOKE_ONLY' if a.smoke else a.output
    if (ROOT/'ai_results').resolve() in [out.resolve(),*out.resolve().parents]: raise ValueError('Do not overwrite original ai_results')
    for folder in [out,out/'models',out/'figures']: folder.mkdir(parents=True,exist_ok=True)
    core=load_core(); torch.set_num_threads(a.threads); core.seed(); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device={device} GRU H64 L1 sequence=60 horizon=10 smoke={a.smoke}',flush=True)
    d,data,sy=core.prepare(a.input,out,a.stride)
    expected={'train':1926,'val':759,'test':4558}; actual={s:len(v[1]) for s,v in data.items()}
    if actual!=expected: raise ValueError(f'Window counts differ from experiment 03: {actual}')
    previous=ROOT/'ai_results'/'split_assignment.csv'
    if previous.exists():
        cols=['Timestamp','Cycle_ID','Segment_ID','Mode','Block','Split','Run_ID']; old=pd.read_csv(previous,usecols=cols); new=pd.read_csv(out/'split_assignment.csv',usecols=cols)
        old['Timestamp']=pd.to_datetime(old.Timestamp); new['Timestamp']=pd.to_datetime(new.Timestamp)
        if not old[cols].equals(new[cols]): raise ValueError('Split assignment differs from experiment 03')
        print('[Check] Original split assignment matches.',flush=True)
    else: print('[Check] Original split file unavailable; window counts match.',flush=True)
    specs=[('GRU_ROI',list(range(8,20)),False),('GRU_Fusion',list(range(20)),False),('GRU_ROI_Residual',list(range(8,20)),True),('GRU_Fusion_Residual',list(range(20)),True),('GRU_Fusion_Extra_Residual',list(range(28)),True)]
    valtruth=sy.inverse_transform(data['val'][1]); valbase=sy.inverse_transform(data['val'][2]); truth=sy.inverse_transform(data['test'][1]); base=sy.inverse_transform(data['test'][2])
    rows=[dict(Model='Persistence',Architecture='None',Inputs=12,**{'Val_'+k:v for k,v in core.metrics(valtruth,valbase).items()})]; histories={}; states={}
    for name,cols,residual in specs:
        print(f'\n[Fit] {name} inputs={len(cols)} residual={residual}',flush=True)
        r,state,h=core.fit(name,'GRU',cols,64,1,residual,data,sy,device,a); rows.append(r); histories[name]=h; states[name]=state
        h.to_csv(out/f'history_{name}.csv',index=False); pd.DataFrame(rows).to_csv(out/'validation_results.csv',index=False)
        torch.save(dict(state_dict=state,architecture='GRU',features=[core.COLS[i] for i in cols],hidden=64,layers=1,residual=residual,roi_start=0 if len(cols)==12 else 8,sequence=60,horizon=10),out/'models'/f'{name}.pt')
        print(f'Best epoch={r["Best_epoch"]} Val RMSE={r["Val_RMSE"]:.6f}',flush=True)
    best=min(rows,key=lambda r:r['Val_MSE'])['Model']; best_ai=min(rows[1:],key=lambda r:r['Val_MSE'])['Model']; print(f'[Validation selection] overall={best}; AI={best_ai}',flush=True)
    preds={'Persistence':base}
    for name,cols,residual in specs:
        model=core.Model('GRU',len(cols),64,1,residual).to(device); model.load_state_dict(states[name]); preds[name]=core.predict(model,core.loader(data['test'],cols,a.batch),device,sy)
    ids=data['test'][3]; origins=data['test'][4]; modes=d.Mode.iloc[ids].to_numpy(); ts=d.Timestamp.iloc[ids]
    pf=pd.DataFrame(dict(Target_Timestamp=ts.to_numpy(),Origin_Timestamp=d.Timestamp.iloc[origins].to_numpy(),Mode=modes)); cell=[]; mode=[]
    for i in range(12): pf[f'Actual_ID{i+1:02d}']=truth[:,i]
    for r in rows:
        n=r['Model']; pr=preds[n]; r.update({'Test_'+k:v for k,v in core.metrics(truth,pr).items()}); r['Selected_by_validation']=n==best; r['Selected_AI_by_validation']=n==best_ai
        for i in range(12):
            cell.append(dict(Model=n,ROI_ID=i+1,**core.metrics(truth[:,i],pr[:,i]))); pf[f'{n}_ID{i+1:02d}']=pr[:,i]
        for md in sorted(set(modes)):
            mask=modes==md; mode.append(dict(Model=n,Mode=md,Windows=int(mask.sum()),**core.metrics(truth[mask],pr[mask])))
    table=pd.DataFrame(rows); cell=pd.DataFrame(cell); mode=pd.DataFrame(mode)
    table.to_csv(out/'model_comparison.csv',index=False); cell.to_csv(out/'per_cell_metrics.csv',index=False); mode.to_csv(out/'per_mode_metrics.csv',index=False); pf.to_csv(out/'test_predictions.csv',index=False)
    pairs=[('BMS effect: direct','GRU_ROI','GRU_Fusion'),('BMS effect: residual','GRU_ROI_Residual','GRU_Fusion_Residual'),('Residual effect: ROI','GRU_ROI','GRU_ROI_Residual'),('Residual effect: fusion','GRU_Fusion','GRU_Fusion_Residual'),('Extra features: residual','GRU_Fusion_Residual','GRU_Fusion_Extra_Residual'),('Fusion residual vs persistence','Persistence','GRU_Fusion_Residual')]
    ix=table.set_index('Model'); effects=[]
    for label,ref,cand in pairs:
        for split in ['Val','Test']:
            e=dict(Comparison=label,Reference=ref,Candidate=cand,Split=split)
            for metric in ['MAE','MSE','RMSE']:
                col=f'{split}_{metric}'; b,c=ix.loc[ref,col],ix.loc[cand,col]; e[f'Reference_{metric}']=b; e[f'Candidate_{metric}']=c; e[f'{metric}_reduction_pct']=100*(b-c)/b if b else np.nan
            effects.append(e)
    effects=pd.DataFrame(effects); effects.to_csv(out/'ablation_effects.csv',index=False)
    bm=mode.pivot(index='Mode',columns='Model',values='RMSE'); bm['BMS_residual_RMSE_reduction_pct']=100*(bm.GRU_ROI_Residual-bm.GRU_Fusion_Residual)/bm.GRU_ROI_Residual.replace(0,np.nan); bm.to_csv(out/'fusion_effect_by_mode.csv')
    (out/'selection.json').write_text(json.dumps(dict(best_overall=best,best_ai=best_ai,exploratory_followup=True,selection_metric='Val_MSE',smoke=a.smoke,epochs=a.epochs,seed=42,hidden=64,layers=1),indent=2))
    t=(ts-ts.iloc[0]).dt.total_seconds().to_numpy()/60; plots(out/'figures',table,cell,mode,effects,histories,t,truth,preds)
    print('\n=== Model comparison ==='); print(table[['Model','Val_MSE','Test_MAE','Test_MSE','Test_RMSE']].to_string(index=False))
    print('\n=== Ablation: positive means lower error ==='); print(effects[['Comparison','Split','MAE_reduction_pct','MSE_reduction_pct','RMSE_reduction_pct']].to_string(index=False)); print(f'\nFinished: {out.resolve()} smoke={a.smoke}',flush=True)

if __name__=='__main__':
    main()
