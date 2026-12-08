"""PPT-ready EDA for the 6S2P battery project. No training or interpolation.
Run in PythonProject30: python 02_data_analysis.py
Optional: python 02_data_analysis.py --input path/to/all_cycles_quality_checked.csv --output figures
"""
from pathlib import Path
import argparse
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

BASE = Path(__file__).resolve().parent
RUN_DIRS = {1: '6S2P_discharge_test_20261130_085700_770131',
            2: '6S2P_discharge_test_20261130_133556_458244'}
ROI = [f'IR_ID{i:02d}_max_C' for i in range(1, 13)]
GROUP = [f'Group_{i:02d}_V' for i in range(1, 7)]02_data_analysis
PAIR = [f'Pair_{i:02d}_Delta_T_C' for i in range(1, 7)]
# Inferred CC-CV transition, not charger telemetry.
CV_V = 24.9
CV_I = 4.8
CV_SAMPLES = 10  # about 30 seconds at 3 s sampling
DPI = 300
COLORS = {'Charge':'#d58b2a','Discharge':'#3678b5','Rest':'#9ca3af','Unknown':'#d45a57'}
CELL_COLORS = list(plt.get_cmap('tab20').colors[::2]) + ['#7556a3','#6a4d32']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':16,
    'axes.titleweight':'bold','axes.labelsize':13,'legend.fontsize':10,
    'axes.spines.top':False,'axes.grid':True,'grid.alpha':.20,'grid.linewidth':.7,
    'savefig.facecolor':'white','figure.facecolor':'white','axes.axisbelow':True})


def flag(s):
    return s.astype(str).str.strip().str.lower().isin(['true','1','1.0'])


def new(title, xlabel='Elapsed time (min)', ylabel=None, size=(10,5.2)):
    fig, ax = plt.subplots(figsize=size, layout='constrained')
    ax.set_title(title, loc='left', pad=12)
    ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    return fig, ax


def save(fig, out, name):
    fig.savefig(out / (name+'.png'), dpi=DPI, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)
    print('[PNG]', name)


def runs(g, col):
    return g.groupby(g[col].ne(g[col].shift()).cumsum(), sort=False)


def shade(ax, g):
    # Invalid electrical rows are unknown, not imputed rest.
    ax.figure.text(.5,.005,'Background: blue = discharge | amber = charge | gray = rest | red = invalid / unknown',ha='center',fontsize=9,color='#555555')
    ax.figure.get_layout_engine().set(rect=(0,.035,1,.965))
    for _, r in runs(g, 'Plot_Mode'):
        a, b = r.t_min.iloc[[0,-1]]
        if b > a:
            ax.axvspan(a,b,color=COLORS.get(r.Plot_Mode.iloc[0], '#9ca3af'),alpha=.09,lw=0)


def masked(g, col):
    return g[col].where(g.Fusion_Valid)


def legend(ax, **kw):
    ax.legend(frameon=False, **kw)


def read_data(path):
    d = pd.read_csv(path, low_memory=False)
    required = ['Timestamp','Cycle_ID','Mode','Total_V','Current_A','Fusion_Valid','ROI_Valid',
                'Acquisition_s','Image_OK','BIN_OK','Image_File','BIN_File','Diff_mV']+ROI+GROUP+PAIR
    missing = [c for c in required if c not in d]
    if missing: raise ValueError(f'Missing columns: {missing}')
    d['Timestamp'] = pd.to_datetime(d.Timestamp, errors='raise')
    for c in ['Fusion_Valid','ROI_Valid','Image_OK','BIN_OK']: d[c]=flag(d[c])
    for c in ['Total_V','Current_A','Diff_mV','Acquisition_s']+ROI+GROUP+PAIR:
        d[c]=pd.to_numeric(d[c],errors='coerce')
    d = d.sort_values(['Cycle_ID','Timestamp']).reset_index(drop=True)
    d['t_min'] = (d.Timestamp-d.groupby('Cycle_ID').Timestamp.transform('min')).dt.total_seconds()/60
    d['dt_s'] = d.groupby('Cycle_ID').Timestamp.diff().dt.total_seconds()
    d['Plot_Mode'] = d.Mode.where(d.Fusion_Valid,'Unknown')
    d.loc[~d.ROI_Valid,ROI+PAIR] = np.nan
    d['T_mean'] = d[ROI].mean(axis=1)
    d['T_max'] = d[ROI].max(axis=1)
    d['T_min'] = d[ROI].min(axis=1)
    d['T_spread'] = d.T_max-d.T_min
    return d


def electrical(g,c,out):
    fig,ax = new(f'Cycle {c:02d} | Pack voltage and current',ylabel='Pack voltage (V)')
    shade(ax,g)
    l1,=ax.plot(g.t_min,masked(g,'Total_V'),color='#245e9b',lw=1.7,label='Pack voltage')
    ax2=ax.twinx(); ax2.grid(False)
    l2,=ax2.plot(g.t_min,masked(g,'Current_A'),color='#c47624',lw=1.3,label='Pack current')
    ax2.set_ylabel('Pack current (A)'); ax2.axhline(0,color='#888888',lw=.7)
    ax.legend([l1,l2],[l1.get_label(),l2.get_label()],loc='lower right',ncol=2,frameon=False)
    ax.set_xlim(g.t_min.min(),g.t_min.max())
    save(fig,out,f'C{c:02d}_01_pack_voltage_current')

    fig,ax = new(f'Cycle {c:02d} | Six series-group voltages',ylabel='Group voltage (V)')
    shade(ax,g)
    for i,k in enumerate(GROUP): ax.plot(g.t_min,masked(g,k),label=f'G{i+1}',lw=1.15)
    legend(ax,ncol=6,loc='upper center'); ax.set_xlim(0,g.t_min.max())
    save(fig,out,f'C{c:02d}_03_group_voltages')

    fig,ax = new(f'Cycle {c:02d} | Series-group voltage imbalance',ylabel='Max - min voltage (mV)')
    shade(ax,g); ax.plot(g.t_min,masked(g,'Diff_mV'),lw=1.3,color='#245e9b')
    ax.set_xlim(0,g.t_min.max()); save(fig,out,f'C{c:02d}_04_voltage_spread')


def charge(g,c,out):
    h=g.loc[g.Plot_Mode.eq('Charge')].copy()
    if h.empty: return {}
    h['charge_min']=(h.Timestamp-h.Timestamp.iloc[0]).dt.total_seconds()/60
    cond=h.Total_V.ge(CV_V)&h.Current_A.lt(CV_I)
    # Require 10 consecutive qualifying records with no long gap.
    cont=h.Timestamp.diff().dt.total_seconds().le(4.5)
    ok=cond.rolling(CV_SAMPLES).sum().eq(CV_SAMPLES)&cont.rolling(CV_SAMPLES-1).sum().eq(CV_SAMPLES-1)
    hits=np.flatnonzero(ok.to_numpy()); cv=None
    if len(hits): cv=float(h.charge_min.iloc[hits[0]-CV_SAMPLES+1])
    # Use full time axis including short rest intervals; gaps in curves stay gaps.
    q=g.loc[h.index[0]:h.index[-1]].copy()
    x=(q.Timestamp-h.Timestamp.iloc[0]).dt.total_seconds()/60
    fig,ax=new(f'Cycle {c:02d} | CC-CV charging (BMS measurements)',xlabel='Time since charge start (min)',ylabel='Pack voltage (V)')
    a,=ax.plot(x,masked(q,'Total_V'),lw=2,color='#245e9b',label='Voltage')
    ax2=ax.twinx(); ax2.grid(False)
    b,=ax2.plot(x,masked(q,'Current_A'),lw=2,color='#c47624',label='Current')
    ax2.set_ylabel('Pack current (A)'); ax2.set_ylim(0,5.8)
    ax.set_xlim(0,float(x.max())); ax.set_ylim(float(q.Total_V.min())-.3,float(q.Total_V.max())+.8)
    if cv is not None:
        ax.axvspan(0,cv,color='#3678b5',alpha=.08); ax.axvspan(cv,float(x.max()),color='#d58b2a',alpha=.10)
        ax.axvline(cv,color='#555555',ls='--',lw=1)
        ax.text(cv/2,.95,'CC region',transform=ax.get_xaxis_transform(),ha='center',va='top',weight='bold')
        ax.text((cv+x.max())/2,.95,'CV region (inferred)',transform=ax.get_xaxis_transform(),ha='center',va='top',weight='bold')
        ax.text(.02,.03,f'Taper onset ~ {cv:.1f} min | inferred from BMS V/I',transform=ax.transAxes,fontsize=10,color='#444444')
    ax.legend([a,b],['Pack voltage','Pack current'],loc='center right',frameon=False)
    save(fig,out,f'C{c:02d}_02_CC_CV_charge')
    return {'Charge_span_min':float(x.max()),'CV_proxy_start_min':cv,
            'CV_proxy_span_min':float(x.max()-cv) if cv is not None else np.nan}


def thermal(g,c,out):
    fig,ax=new(f'Cycle {c:02d} | Temperature of 12 cell ROIs',ylabel='ROI maximum temperature (°C)')
    shade(ax,g)
    for i,k in enumerate(ROI): ax.plot(g.t_min,g[k],lw=1.05,color=CELL_COLORS[i],label=f'ID {i+1:02d}')
    legend(ax,ncol=6,loc='upper right'); ax.set_xlim(0,g.t_min.max())
    save(fig,out,f'C{c:02d}_05_cell_temperatures')
    fig,ax=new(f'Cycle {c:02d} | Pack thermal envelope',ylabel='ROI maximum temperature (°C)')
    shade(ax,g)
    ax.fill_between(g.t_min.to_numpy(),g.T_min.to_numpy(),g.T_max.to_numpy(),alpha=.18,color='#d58b2a',label='Min-max across 12 ROIs')
    ax.plot(g.t_min,g.T_mean,lw=2,color='#245e9b',label='Mean across ROIs'); ax.plot(g.t_min,g.T_max,lw=1,color='#b64f3a',label='Hottest ROI')
    legend(ax,loc='upper right'); ax.set_xlim(0,g.t_min.max()); save(fig,out,f'C{c:02d}_06_thermal_envelope')
    fig,ax=new(f'Cycle {c:02d} | Parallel-cell temperature differences',ylabel='Signed temperature difference (°C)')
    shade(ax,g)
    for i,k in enumerate(PAIR): ax.plot(g.t_min,g[k],lw=1.1,label=f'ID {2*i+1} - {2*i+2}')
    ax.axhline(0,color='#777777',lw=.7); legend(ax,ncol=3,loc='best'); ax.set_xlim(0,g.t_min.max())
    save(fig,out,f'C{c:02d}_07_parallel_delta_T')


def phase_rows(g,mode):
    return g.loc[g.Plot_Mode.eq(mode)]


def selected(g):
    dis=phase_rows(g,'Discharge'); ch=phase_rows(g,'Charge')
    result={}
    if len(dis):
        pre=g.loc[g.index<dis.index[0]]
        if len(pre): result['before_discharge']=pre.iloc[-1]
        result['discharge_peak']=dis.loc[dis.T_max.idxmax()]
        result['discharge_end']=dis.iloc[-1]
    if len(ch):
        result['charge_start']=ch.iloc[0]
        result['charge_peak']=ch.loc[ch.T_max.idxmax()]
        result['charge_end']=ch.iloc[-1]
        result['final_rest']=g.iloc[-1]
    return result


def spatial(g,c,out):
    dis=phase_rows(g,'Discharge')
    if dis.empty: return
    r=dis.loc[dis.T_max.idxmax()]
    # Layout viewed from camera: top row 6..1, bottom row 7..12.
    order=np.array([[6,5,4,3,2,1],[7,8,9,10,11,12]])
    vals=r[ROI].astype(float).to_numpy()[order-1]
    fig,ax=new(f'Cycle {c:02d} | Cell temperature map at discharge peak',xlabel='',size=(10,4.1))
    im=ax.imshow(vals,cmap='inferno',vmin=35,vmax=55,aspect='equal')
    for i in range(2):
        for j in range(6):
            v=vals[i,j]; ax.text(j,i,f'ID {order[i,j]:02d}\n{v:.1f}°C',ha='center',va='center',color='white' if v<49 else '#191919',weight='bold',fontsize=13)
    for j in [1.5,3.5]: ax.axvline(j,color='white',lw=2)
    ax.axhline(.5,color='white',lw=2); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel(f'Same instant: {r.Timestamp:%H:%M:%S} | 2D ROI schematic, not a camera image')
    fig.colorbar(im,ax=ax,label='ROI maximum (°C)',shrink=.85)
    save(fig,out,f'C{c:02d}_08_spatial_heatmap')


def cooling(d,out):
    fig,ax=new('Cooling after discharge | Observed rest interval',xlabel='Time after final discharge (min)',ylabel='Mean of 12 ROI maxima (°C)')
    for c,g in d.groupby('Cycle_ID'):
        dis=phase_rows(g,'Discharge'); ch=phase_rows(g,'Charge')
        if dis.empty or ch.empty: continue
        r=g.loc[(g.index>dis.index[-1])&(g.index<ch.index[0])]
        if len(r): ax.plot((r.Timestamp-dis.Timestamp.iloc[-1]).dt.total_seconds()/60,r.T_mean,lw=1.8,label=f'Cycle {c:02d} ({len(r)} rows)')
    legend(ax); save(fig,out,'compare_04_discharge_cooling')
    fig,ax=new('Cooling after charge | Observed rest interval',xlabel='Time after final charge (min)',ylabel='Mean of 12 ROI maxima (°C)')
    for c,g in d.groupby('Cycle_ID'):
        ch=phase_rows(g,'Charge')
        if ch.empty: continue
        r=g.loc[g.index>ch.index[-1]]
        if len(r): ax.plot((r.Timestamp-ch.Timestamp.iloc[-1]).dt.total_seconds()/60,r.T_mean,lw=1.8,label=f'Cycle {c:02d} ({len(r)} rows)')
    legend(ax); save(fig,out,'compare_05_charge_cooling')


def comparison(d,out):
    cycles=list(d.Cycle_ID.unique()); x=np.arange(12); w=.75/len(cycles)
    fig,ax=new('Discharge peak temperature by cell | Cycle comparison',xlabel='Cell ROI',ylabel='Maximum temperature (°C)')
    for j,(c,g) in enumerate(d.groupby('Cycle_ID')):
        vals=phase_rows(g,'Discharge')[ROI].max().to_numpy()
        ax.bar(x+(j-(len(cycles)-1)/2)*w,vals,width=w,label=f'Cycle {c:02d}')
    ax.set_xticks(x,[f'{i:02d}' for i in range(1,13)]); ax.set_ylim(0,60); legend(ax)
    save(fig,out,'compare_01_discharge_cell_peaks')
    fig,ax=new('Parallel-cell imbalance | Cycle comparison',xlabel='Parallel group',ylabel='Maximum absolute temperature difference (°C)')
    x=np.arange(6)
    for j,(c,g) in enumerate(d.groupby('Cycle_ID')):
        vals=g[PAIR].abs().max().to_numpy()
        bars=ax.bar(x+(j-(len(cycles)-1)/2)*w,vals,width=w,label=f'Cycle {c:02d}')
        ax.bar_label(bars,fmt='%.1f',padding=2,fontsize=10)
    ax.set_xticks(x,[f'{2*i+1}-{2*i+2}' for i in range(6)]); ax.set_ylim(0,max(8, d[PAIR].abs().max().max()*1.2)); legend(ax)
    save(fig,out,'compare_02_parallel_max_delta')
    fig,ax=new('Temperature evolution during discharge | Cycle comparison',xlabel='Time since first discharge (min)',ylabel='ROI temperature (°C)')
    for c,g in d.groupby('Cycle_ID'):
        h=phase_rows(g,'Discharge')
        if h.empty: continue
        r=g.loc[h.index[0]:h.index[-1]]; x=(r.Timestamp-h.Timestamp.iloc[0]).dt.total_seconds()/60
        l,=ax.plot(x,r.T_mean,lw=2,label=f'Cycle {c:02d} mean'); ax.plot(x,r.T_max,color=l.get_color(),ls='--',lw=1.5,label=f'Cycle {c:02d} hottest')
    legend(ax); save(fig,out,'compare_03_discharge_temperature')
    cooling(d,out)


def quality(d,out):
    fig,ax=new('Dataset preprocessing | Fusion-valid records',xlabel='Cycle',ylabel='Number of records')
    a=d.groupby('Cycle_ID').Fusion_Valid.agg(['sum','size']); x=np.arange(len(a)); good=a['sum'].to_numpy(); bad=(a['size']-a['sum']).to_numpy()
    b=ax.bar(x,good,color='#3678b5',label='Retained'); r=ax.bar(x,bad,bottom=good,color='#d45a57',label='Excluded')
    ax.bar_label(b,labels=[f'{v:,}' for v in good],label_type='center',color='white',weight='bold')
    ax.bar_label(r,labels=[f'{v:,}' if v else '' for v in bad],padding=3); ax.set_xticks(x,[f'Cycle {c:02d}' for c in a.index]); ax.set_ylim(0,a['size'].max()*1.15); legend(ax)
    save(fig,out,'quality_01_preprocessing_counts')
    fig,ax=new('Data continuity | BMS fusion validity and ROI availability',ylabel='Cycle / data stream',size=(10,3.6))
    yt=[]; yl=[]
    for j,(c,g) in enumerate(d.groupby('Cycle_ID')):
        for k,col in enumerate(['Fusion_Valid','ROI_Valid']):
            y=2*j+k; yt.append(y); yl.append(f'C{c:02d} '+('Fusion' if k==0 else 'ROI'))
            for _,r in runs(g,col):
                start=r.t_min.iloc[0]; dur=r.t_min.iloc[-1]-start+3/60
                ax.broken_barh([(start,dur)],(y-.32,.64),facecolors='#3678b5' if r[col].iloc[0] else '#d45a57',linewidth=0)
    ax.set_yticks(yt,yl); ax.invert_yaxis(); ax.set_xlim(left=0)
    ax.legend(handles=[Rectangle((0,0),1,1,color='#3678b5',label='Valid'),Rectangle((0,0),1,1,color='#d45a57',label='Invalid')],loc='upper center',bbox_to_anchor=(.5,-.20),ncol=2,frameon=False)
    save(fig,out,'quality_02_missing_timeline')
    fig,ax=new('Sampling interval distribution',xlabel='Actual interval (s)',ylabel='Record count')
    for c,g in d.groupby('Cycle_ID'):
        vals=g.dt_s.dropna(); ax.hist(vals,bins=50,histtype='step',lw=1.7,label=f'Cycle {c:02d}: mean {vals.mean():.4f} s')
    ax.set_yscale('log'); ax.axvline(3,color='#888888',ls='--',label='3 s target'); legend(ax); save(fig,out,'quality_03_sampling_interval')
    fig,ax=new('Data acquisition latency',xlabel='Elapsed time (min)',ylabel='Acquisition time (s)')
    for c,g in d.groupby('Cycle_ID'): ax.plot(g.t_min,g.Acquisition_s,lw=.8,alpha=.8,label=f'Cycle {c:02d}')
    ax.axhline(3,color='#888888',ls='--',label='3 s sampling interval'); legend(ax); save(fig,out,'quality_04_acquisition_latency')


def snapshots(d,out,logs):
    folder=out/'thermal_snapshots'; folder.mkdir(exist_ok=True)
    rows=[]; jpg_count=bin_count=0
    for c,g in d.groupby('Cycle_ID'):
        run=logs/RUN_DIRS.get(int(c),'')
        for phase,r in selected(g).items():
            stem=f'C{c:02d}_{phase}'
            item={'Cycle_ID':c,'Phase':phase,'Timestamp':r.Timestamp,'ROI_peak_C':r.T_max,
                  'Image_File':r.Image_File,'BIN_File':r.BIN_File,'JPG_copied':False,'BIN_rendered':False}
            jpg=run/str(r.Image_File); binary=run/str(r.BIN_File)
            if jpg.is_file(): shutil.copy2(jpg,folder/(stem+'_original.jpg')); item['JPG_copied']=True; jpg_count+=1
            if binary.is_file() and binary.stat().st_size==384*288*4:
                a=np.fromfile(binary,dtype='<f4').reshape(288,384)
                if np.isfinite(a).all() and a.min()>-100 and a.max()<500:
                    fig,ax=plt.subplots(figsize=(8,5.8),layout='constrained')
                    im=ax.imshow(a,cmap='inferno',vmin=10,vmax=60); ax.axis('off')
                    ax.set_title(f'Cycle {c:02d} | {phase.replace("_"," ")}\n{r.Timestamp:%H:%M:%S} | float32 BIN interpretation')
                    fig.colorbar(im,ax=ax,label='Interpreted temperature (°C)',shrink=.85,extend='both')
                    save(fig,folder,stem+'_BIN'); item['BIN_rendered']=True; bin_count+=1
            rows.append(item)
    pd.DataFrame(rows).to_csv(folder/'snapshot_index.csv',index=False,encoding='utf-8-sig')
    print(f'[Snapshots] JPG copied={jpg_count}, BIN rendered={bin_count}; selected={len(rows)}')
    if not jpg_count: print('[Note] No matching run images locally. CSV graphs are still complete.')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input',type=Path,default=BASE/'processed_data'/'all_cycles_quality_checked.csv'); ap.add_argument('--output',type=Path,default=BASE/'figures'); ap.add_argument('--logs',type=Path,default=BASE/'logs'); args=ap.parse_args()
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    d=read_data(args.input); summaries=[]
    for c,g in d.groupby('Cycle_ID'):
        c=int(c); electrical(g,c,out); cc=charge(g,c,out); thermal(g,c,out); spatial(g,c,out)
        dis=phase_rows(g,'Discharge'); ch=phase_rows(g,'Charge')
        summaries.append({'Cycle_ID':c,'Rows':len(g),'Fusion_valid':int(g.Fusion_Valid.sum()),'ROI_valid':int(g.ROI_Valid.sum()),'Elapsed_min':g.t_min.max(),'Mean_interval_s':g.dt_s.mean(),'Discharge_peak_C':dis.T_max.max(),'Charge_peak_C':ch.T_max.max(),'Max_parallel_delta_C':g[PAIR].abs().max().max(),'Max_charge_A':ch.Current_A.max(),'Max_discharge_A':-dis.Current_A.min(),'Max_pack_V':masked(g,'Total_V').max(),**cc})
    comparison(d,out); quality(d,out); snapshots(d,out,args.logs)
    pd.DataFrame(summaries).to_csv(out/'eda_summary.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(summaries).round(3).to_string(index=False))
    print(f'Finished. Saved to {out.resolve()}')

if __name__=='__main__':
    main()
