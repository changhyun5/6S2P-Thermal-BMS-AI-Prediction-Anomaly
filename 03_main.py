"""6S2P ROI temperature forecasting. Run in PythonProject30."""
from pathlib import Path
import argparse, itertools, random, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parent
BMS=['Total_V','Current_A']+[f'Group_{i:02d}_V' for i in range(1,7)]
ROI=[f'IR_ID{i:02d}_max_C' for i in range(1,13)]
EXTRA=[f'Pair_{i:02d}_Delta_T_C' for i in range(1,7)]+['Current_Squared_A2','Diff_mV']
COLS=BMS+ROI+EXTRA
SEQ,HORIZON,SEED=60,10,42

def seed():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

def prepare(path,out,stride):
    d=pd.read_csv(path); d.Timestamp=pd.to_datetime(d.Timestamp,errors='raise')
    d=d.sort_values(['Cycle_ID','Timestamp']).reset_index(drop=True)
    if set(d.Cycle_ID)!={1,2} or d.Segment_ID.isna().any() or d.duplicated(['Cycle_ID','Timestamp']).any(): raise ValueError('Invalid cycles/segments/timestamps')
    if not np.isfinite(d[COLS].to_numpy(float)).all(): raise ValueError('Nonfinite input')
    d['Split']=''; d['Block']=''
    for (cy,sid),g in d.groupby(['Cycle_ID','Segment_ID'],sort=False):
        ix=g.index.to_numpy(); n=len(ix)
        if not g.Timestamp.diff().dt.total_seconds().dropna().between(2,4.5).all(): raise ValueError(f'Time gap in {sid}')
        if cy==2:
            d.loc[ix,'Split']='test'; d.loc[ix,'Block']=sid; continue
        # Chronological 80/20 within each major block of cycle 1.
        charge=np.flatnonzero(g.Mode.to_numpy()=='Charge')
        if len(charge):
            a,b=int(charge[0]),int(charge[-1])+1; mid=(a+b)//2
            blocks=[(0,a,'precharge'),(a,mid,'early_charge'),(mid,b,'late_charge'),(b,n,'rest')]
        else: blocks=[(0,n,'discharge_rest')]
        for a,b,label in blocks:
            ids=ix[a:b]
            if not len(ids): continue
            cut=int(len(ids)*.8)
            if min(cut,len(ids)-cut)<SEQ+HORIZON: cut=len(ids)
            d.loc[ids[:cut],'Split']='train'; d.loc[ids[cut:],'Split']='val'; d.loc[ids,'Block']=f'{sid}_{label}'
    assert (d.Split!='').all()
    keys=d[['Cycle_ID','Segment_ID','Split']]; d['Run_ID']=keys.ne(keys.shift()).any(axis=1).cumsum()
    d[['Timestamp','Cycle_ID','Segment_ID','Mode','Block','Split','Run_ID']].to_csv(out/'split_assignment.csv',index=False)
    tr=d.Split.eq('train'); sx=StandardScaler().fit(d.loc[tr,COLS]); sy=StandardScaler().fit(d.loc[tr,ROI])
    assert np.allclose(sx.mean_[8:20],sy.mean_) and np.allclose(sx.scale_[8:20],sy.scale_)
    x=sx.transform(d[COLS]).astype('float32'); y=sy.transform(d[ROI]).astype('float32')
    data={}
    for s in ['train','val','test']:
        xx,yy,last,targets,origins=[],[],[],[],[]
        for _,g in d[d.Split==s].groupby('Run_ID',sort=False):
            ix=g.index.to_numpy()
            for k in range(SEQ-1,len(ix)-HORIZON,stride if s=='train' else 1):
                start,end,target=ix[k-SEQ+1],ix[k],ix[k+HORIZON]
                xx.append(x[start:end+1]); yy.append(y[target]); last.append(y[end]); targets.append(target); origins.append(end)
        if not targets: raise ValueError(f'No windows: {s}')
        data[s]=tuple(np.asarray(v,dtype='float32' if j<3 else 'int64') for j,v in enumerate([xx,yy,last,targets,origins]))
    summary=pd.DataFrame([dict(Split=s,Rows=int(d.Split.eq(s).sum()),Windows=len(v[1]),Stride=stride if s=='train' else 1) for s,v in data.items()]); print(summary.to_string(index=False),flush=True); summary.to_csv(out/'split_summary.csv',index=False)
    print(pd.crosstab(d.Split,d.Mode).to_string(),flush=True)
    pd.DataFrame([dict(Split=s,Mode=m,Windows=n) for s,v in data.items() for m,n in d.Mode.iloc[v[3]].value_counts().items()]).to_csv(out/'target_mode_counts.csv',index=False)
    (out/'scalers.json').write_text(json.dumps(dict(features=COLS,targets=ROI,x_mean=sx.mean_.tolist(),x_scale=sx.scale_.tolist(),y_mean=sy.mean_.tolist(),y_scale=sy.scale_.tolist(),sequence=SEQ,horizon=HORIZON,seed=SEED),indent=2))
    return d,data,sy

class Model(nn.Module):
    def __init__(self,kind,dim,h,l,residual=False):
        super().__init__(); self.residual=residual
        self.rnn=(nn.LSTM if kind=='LSTM' else nn.GRU)(dim,h,l,batch_first=True,dropout=.1 if l>1 else 0.)
        self.head=nn.Linear(h,12)
        if residual: nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self,x):
        z=self.head(self.rnn(x)[0][:,-1,:])
        return z+x[:,-1,8:20] if self.residual else z

def metrics(y,p):
    e=p-y; mse=float(np.mean(e**2)); return dict(MAE=float(np.mean(np.abs(e))),MSE=mse,RMSE=float(np.sqrt(mse)))
def loader(data,cols,batch,shuffle=False):
    return DataLoader(TensorDataset(torch.from_numpy(data[0][:,:,cols].copy()),torch.from_numpy(data[1])),batch_size=batch,shuffle=shuffle,num_workers=0,generator=torch.Generator().manual_seed(SEED) if shuffle else None)
def predict(model,dl,device,sy):
    model.eval(); p=[]
    with torch.no_grad():
        for x,_ in dl: p.append(model(x.to(device)).cpu().numpy())
    return sy.inverse_transform(np.concatenate(p))
def fit(name,kind,cols,h,l,residual,data,sy,device,a):
    seed(); model=Model(kind,len(cols),h,l,residual).to(device)
    tr=loader(data['train'],cols,a.batch,True); va=loader(data['val'],cols,a.batch)
    opt=torch.optim.Adam(model.parameters(),lr=.001); lossfn=nn.MSELoss()
    truth=sy.inverse_transform(data['val'][1]); best=float('inf'); stale=0; hist=[]; t=time.perf_counter()
    for ep in range(1,a.epochs+1):
        model.train(); total=0; count=0
        for x,y in tr:
            x,y=x.to(device),y.to(device); opt.zero_grad(set_to_none=True); loss=lossfn(model(x),y); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); total+=loss.item()*len(x); count+=len(x)
        m=metrics(truth,predict(model,va,device,sy)); score=m['MSE']
        if not np.isfinite(score): raise RuntimeError('Nonfinite validation loss')
        hist.append(dict(Epoch=ep,Train_scaled_MSE=total/count,Val_MSE=score,Val_MAE=m['MAE']))
        if score<best-1e-8:
            best=score; bm=m; be=ep; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; stale=0
        else: stale+=1
        if ep==1 or ep%5==0: print(f'  epoch {ep:02d} scaled train MSE={total/count:.5f} val MSE={score:.5f}',flush=True)
        if stale>=a.patience: break
    r=dict(Model=name,Architecture=kind,Hidden=h,Layers=l,Inputs=len(cols),Residual=residual,Best_epoch=be,Parameters=sum(p.numel() for p in model.parameters()),Train_seconds=time.perf_counter()-t,**{'Val_'+k:v for k,v in bm.items()})
    return r,state,pd.DataFrame(hist)

def savefig(out,name):
    plt.tight_layout(); plt.savefig(out/f'{name}.png',dpi=250,bbox_inches='tight'); plt.close()
def figures(out,d,data,truth,preds,table,best,fused,hist):
    plt.figure(figsize=(10,4.5)); t=table.sort_values('Val_MSE'); plt.bar(t.Model,t.Val_RMSE); plt.xticks(rotation=25,ha='right'); plt.ylabel('RMSE (°C)'); plt.title('Validation model comparison'); savefig(out,'01_validation_comparison')
    plt.figure(figsize=(10,4.5)); table.set_index('Model')[['Test_MAE','Test_RMSE']].plot.bar(ax=plt.gca()); plt.xticks(rotation=25,ha='right'); plt.ylabel('Error (°C)'); plt.title('Cycle 2 test comparison'); savefig(out,'02_test_comparison')
    plt.figure(figsize=(10,4.5))
    for name,h in hist.items(): plt.plot(h.Epoch,h.Val_MSE,label=name)
    plt.yscale('log'); plt.xlabel('Epoch'); plt.ylabel('Validation MSE (°C²)'); plt.legend(fontsize=8); savefig(out,'03_learning_curves')
    ts=d.Timestamp.iloc[data['test'][3]]; t=(ts-ts.iloc[0]).dt.total_seconds().to_numpy()/60
    names=list(dict.fromkeys(['Persistence',best,fused]))
    for i in [-1]+list(range(12)):
        plt.figure(figsize=(10,4)); f=(lambda a:a.mean(1)) if i==-1 else (lambda a:a[:,i])
        plt.plot(t,f(truth),label='Actual',linewidth=1.8)
        for name in names: plt.plot(t,f(preds[name]),label=name,linewidth=.9,alpha=.85)
        plt.xlabel('Minutes from first test target'); plt.ylabel('Temperature (°C)'); plt.title('Mean ROI temperature' if i==-1 else f'ROI {i+1:02d}'); plt.legend(fontsize=8); savefig(out,'04_test_mean_temperature' if i==-1 else f'05_ROI_{i+1:02d}_prediction')
    plt.figure(figsize=(10,4)); x=np.arange(12); w=.8/len(names)
    for j,name in enumerate(names): plt.bar(x+(j-(len(names)-1)/2)*w,np.abs(preds[name]-truth).mean(0),w,label=name)
    plt.xticks(x,range(1,13)); plt.xlabel('ROI ID'); plt.ylabel('MAE (°C)'); plt.legend(); savefig(out,'06_per_cell_MAE')
    plt.figure(figsize=(10,4)); plt.imshow((truth-preds[fused]).T,aspect='auto',cmap='coolwarm',extent=[t[0],t[-1],12.5,.5]); plt.colorbar(label='Actual − predicted (°C)'); plt.yticks(range(1,13)); plt.xlabel('Minutes from first test target'); plt.ylabel('ROI ID'); plt.title(f'{fused}: residual map (not fault labels)'); savefig(out,'07_residual_heatmap')

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,default=ROOT/'processed_data'/'fusion_ready.csv'); p.add_argument('--output',type=Path,default=ROOT/'ai_results'); p.add_argument('--epochs',type=int,default=25); p.add_argument('--patience',type=int,default=5); p.add_argument('--batch',type=int,default=128); p.add_argument('--stride',type=int,default=2); p.add_argument('--threads',type=int,default=2); p.add_argument('--smoke',action='store_true'); p.add_argument('--skip-improvements',action='store_true'); a=p.parse_args()
    if min(a.epochs,a.patience,a.batch,a.stride,a.threads)<1: p.error('positive values required')
    if a.smoke: a.epochs=1; a.output=a.output/'SMOKE_ONLY'
    out=a.output; out.mkdir(parents=True,exist_ok=True); (out/'models').mkdir(exist_ok=True); (out/'figures').mkdir(exist_ok=True)
    seed(); torch.set_num_threads(a.threads); device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); print(f'Device={device} sequence={SEQ} horizon={HORIZON}',flush=True)
    d,data,sy=prepare(a.input,out,a.stride)
    specs=[('LSTM_BMS','LSTM',list(range(8))),('LSTM_ROI','LSTM',list(range(8,20))),('LSTM_Fusion','LSTM',list(range(20))),('GRU_Fusion','GRU',list(range(20)))]
    grid=[(32,1)] if a.smoke else list(itertools.product([32,64],[1,2]))
    results=[]; chosen={}; hist={}; configs={}
    base=dict(Model='Persistence',Architecture='None',Inputs=12,**{'Val_'+k:v for k,v in metrics(sy.inverse_transform(data['val'][1]),sy.inverse_transform(data['val'][2])).items()}); print('[Persistence validation]',base,flush=True)
    def run(name,kind,cols,settings,residual=False):
        for h,l in settings:
            print(f'\n[Fit] {name} hidden={h} layers={l}',flush=True)
            r,state,history=fit(name,kind,cols,h,l,residual,data,sy,device,a); results.append(r)
            history.to_csv(out/f'history_{name}_H{h}_L{l}.csv',index=False); pd.DataFrame(results).to_csv(out/'grid_search.csv',index=False)
            print(f'  Best epoch={r["Best_epoch"]} Val RMSE={r["Val_RMSE"]:.4f} seconds={r["Train_seconds"]:.1f}',flush=True)
            if name not in chosen or r['Val_MSE']<chosen[name][0]['Val_MSE']:
                chosen[name]=(r,state); hist[name]=history; configs[name]=(kind,cols,h,l,residual)
                torch.save(dict(state_dict=state,architecture=kind,features=[COLS[i] for i in cols],hidden=h,layers=l,residual=residual,sequence=SEQ,horizon=HORIZON),out/'models'/f'{name}.pt')
    for name,kind,cols in specs: run(name,kind,cols,grid)
    fused_base=min(['LSTM_Fusion','GRU_Fusion'],key=lambda n:chosen[n][0]['Val_MSE'])
    if not a.skip_improvements:
        kind,cols,h,l,_=configs[fused_base]; run(kind+'_Fusion_Extra',kind,list(range(28)),[(h,l)]); run(kind+'_Fusion_Residual',kind,list(range(20)),[(h,l)],True)
    allval=[base]+[r for r,_ in chosen.values()]; best=min(allval,key=lambda r:r['Val_MSE'])['Model']; fused=min([n for n in chosen if 'Fusion' in n],key=lambda n:chosen[n][0]['Val_MSE'])
    print(f'[Validation selection] overall={best}, fusion={fused}',flush=True)
    (out/'selection.json').write_text(json.dumps(dict(best_overall=best,best_fusion=fused,base_fusion=fused_base,smoke=a.smoke,epochs=a.epochs,train_stride=a.stride),indent=2))
    # Test only after configuration selection based on validation.
    truth=sy.inverse_transform(data['test'][1]); preds={'Persistence':sy.inverse_transform(data['test'][2])}
    for name,(r,state) in chosen.items():
        kind,cols,h,l,residual=configs[name]; m=Model(kind,len(cols),h,l,residual).to(device); m.load_state_dict(state); preds[name]=predict(m,loader(data['test'],cols,a.batch),device,sy)
    rows=[]; cell=[]; mode=[]; ids=data['test'][3]; origins=data['test'][4]
    pf=pd.DataFrame(dict(Target_Timestamp=d.Timestamp.iloc[ids].to_numpy(),Origin_Timestamp=d.Timestamp.iloc[origins].to_numpy(),Mode=d.Mode.iloc[ids].to_numpy()))
    for i in range(12): pf[f'Actual_ID{i+1:02d}']=truth[:,i]
    for r in allval:
        name=r['Model']; pred=preds[name]; rows.append(dict(**r,**{'Test_'+k:v for k,v in metrics(truth,pred).items()},Selected_by_validation=name==best))
        for i in range(12): cell.append(dict(Model=name,ROI_ID=i+1,**metrics(truth[:,i],pred[:,i]))); pf[f'{name}_ID{i+1:02d}']=pred[:,i]
        for md in sorted(pf.Mode.unique()):
            mask=pf.Mode.to_numpy()==md; mode.append(dict(Model=name,Mode=md,Windows=int(mask.sum()),**metrics(truth[mask],pred[mask])))
    table=pd.DataFrame(rows); table.to_csv(out/'model_comparison.csv',index=False); pd.DataFrame(cell).to_csv(out/'per_cell_metrics.csv',index=False); pd.DataFrame(mode).to_csv(out/'per_mode_metrics.csv',index=False); pf.to_csv(out/'test_predictions.csv',index=False)
    figures(out/'figures',d,data,truth,preds,table,best,fused,hist)
    print(table[['Model','Val_MSE','Test_MAE','Test_MSE','Test_RMSE','Selected_by_validation']].to_string(index=False),flush=True); print(f'Finished: {out.resolve()} smoke={a.smoke}',flush=True)

if __name__=='__main__': main()
