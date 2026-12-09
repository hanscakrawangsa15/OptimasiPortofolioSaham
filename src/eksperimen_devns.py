"""EAS DE-VNS: full protocol or isolated smoke test. Run from repository root."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
import sys, json, argparse, itertools, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import config
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import eksperimen
from algorithms import de, devns
from algorithms.brute_force_k2 import brute_force_k2
from data import muat_jendela, buat_problem
from parameter import kw_terpilih
from penalaan import pilih
from evaluasi import nilai_uji, metrik_uji, komponen_akhir
from functools import lru_cache
FEE=dict(biaya_beli=.001933,biaya_jual=.003933,anggaran_biaya_jual=True)
BASE={**de.DE_PARAM,**kw_terpilih('DE')}
KS=(2,3,5,7,10)
@lru_cache(None)
def window(name): return muat_jendela(name)

def one(task):
    algo,data,K,seed,budget,prm,fee,record=task
    w=window(data); P=buat_problem(w,K,D=config.D_UTAMA,mult=config.TUNING_MULT,**fee)
    r=(de if algo=='DE' else devns).run(P,budget=budget,seed=seed,**prm,**({'trace_vns':record} if algo=='DEVNS' else {}))
    pos=r.lots*P.harga_lot; beli=float(pos.sum()*P.biaya_beli); jual=float(pos @ (P.biaya_jual*(1+P.mu))); kas=P.D-pos.sum()-beli
    nilai=nilai_uji(P,r.lots,w['return_uji']); m=metrik_uji(nilai,P.D); sa,ka=komponen_akhir(P,r.lots,w['return_uji'])
    assert r.n_eval==budget and (r.lots>=0).all() and (r.lots>0).sum()<=K
    assert (pos/P.D<=P.cap+1e-9).all() and kas>=-1e-6
    if P.anggaran_biaya_jual: assert kas>=jual-1e-6
    if P.batas_biaya is not None: assert beli+jual<=P.batas_biaya*P.D+1e-6
    assert r.feasible==(r.viol<=0) and abs(r.viol-max(0,r.sigma-P.sigma_max))<1e-9
    keys=dict(algoritma=algo,data=data,K=K,seed=seed)
    row=dict(**keys,sigma_max=P.sigma_max,R=r.R,sigma=r.sigma,viol=r.viol,layak=r.feasible,n_eval=r.n_eval,eval_terbaik=r.n_eval_best,detik=r.seconds,jumlah_saham=int((r.lots>0).sum()),kas=float((P.D-pos.sum())/P.D),kas_aktual=kas/P.D,g0=float(r.x[-1]),lots=';'.join(map(str,r.lots)),return_uji_total=m['total'],return_uji_tahunan=m['setara_tahun'],vol_uji=m['vol'],mdd_uji=m['mdd'],sharpe_uji=m['sharpe'],cvar95_uji=m['cvar95'],shrinkage=m['setara_tahun']-r.R,nilai_akhir_uji=float(nilai[-1]),saham_akhir_uji=sa,kas_akhir_uji=ka,risiko_uji_memenuhi=bool(m['vol']<=P.sigma_max),saham=float(pos.sum()),beli=beli,jual=jual,total=beli+jual,kas_rp=kas,modal_cukup=bool(kas>=jual-1e-6),kas_cukup=bool(kas>=jual-1e-6),**getattr(r,'vns_stats',{}))
    return row,[dict(**keys,n_eval=n,R=v) for n,v in r.history] if record else [],[dict(**keys,**x) for x in getattr(r,'vns_calls',[])],[dict(**keys,**x) for x in getattr(r,'vns_events',[])]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--workers',type=int,default=1); ap.add_argument('--smoke',action='store_true'); a=ap.parse_args()
    out=ROOT/'hasil'/'csv'/('devns_smoke' if a.smoke else ''); out.mkdir(parents=True,exist_ok=True)
    budget=2000 if a.smoke else config.BUDGET_EVAL
    seeds=range(2) if a.smoke else range(30); wfseeds=range(2) if a.smoke else range(10); extra=range(2) if a.smoke else range(20); tune=range(100,102) if a.smoke else range(100,130)
    pool=ProcessPoolExecutor(max_workers=a.workers) if a.workers>1 else None
    def run(label,tasks):
        t=time.perf_counter(); tasks=list(tasks); res=list(pool.map(one,tasks,chunksize=4)) if pool else list(map(one,tasks)); print(f'{label}: {len(res)} run, {time.perf_counter()-t:.1f}s',flush=True); return res
    def save(name,rows):
        df=pd.DataFrame(rows); df.to_csv(out/f'devns_{name}.csv',index=False); return df
    def tasks(algos,ds,ks,ss,prm,fee=FEE,record=False):
        return [(a,d,k,s,budget,prm if a=='DEVNS' else BASE,fee,record) for a,d,k,s in itertools.product(algos,ds,ks,ss)]
    try:
        grid=[]
        for interval,quota in itertools.product((5,10,20),(100,200)):
            prm={**BASE,'interval':interval,'kuota_vns':quota,'batch_local':10}
            for row,*_ in run(f'tuning {interval}/{quota}',tasks(['DEVNS'],['jendela_1'],[7],tune,prm)):
                grid.append(dict(**row,interval=interval,kuota_vns=quota))
        df=save('fase1_grid',grid); summary=df.groupby(['interval','kuota_vns']).agg(median=('R','median'),std=('R',lambda x:x.std(ddof=0)),layak=('layak','mean')).reset_index(); save('fase1_ringkas',summary)
        eligible=summary[summary.layak==1]; assert len(eligible),'Tidak ada konfigurasi 100% layak pada penalaan'
        b=pilih(eligible); prm={**BASE,'interval':int(b.interval),'kuota_vns':int(b.kuota_vns),'batch_local':10}
        frozen={'DEVNS':dict(parameter=prm,fees=FEE,tuning_seeds=list(tune),anggaran=budget,median_R_penalaan=float(b['median']),std_R_penalaan=float(b['std']),aturan='median dalam toleransi 0.001, std terkecil, lalu median tertinggi; grid tetap 6 titik',versi='v2_lot_aware_trace',smoke=a.smoke)}
        (out/'devns_parameter_beku.json').write_text(json.dumps(frozen,indent=2),encoding='utf-8'); print('Parameter:',prm,flush=True)
        fixed=run('kasus tetap',tasks(['DE','DEVNS'],['kasus_tetap'],KS,seeds,prm,record=True)); walk=run('walkforward',tasks(['DE','DEVNS'],[f'jendela_{i}' for i in range(1,6)],KS,wfseeds,prm))
        f=save('kasus_tetap',[x[0] for x in fixed]); wf=save('walkforward',[x[0] for x in walk]); save('konvergensi',[h for x in fixed for h in x[1]]); save('trace_vns',[h for x in fixed for h in x[2]]); save('trace_neighborhood',[h for x in fixed for h in x[3]])
        P=buat_problem(window('kasus_tetap'),2,**FEE); ref=brute_force_k2(P)['kas bebas'][0]; assert f.loc[f.K==2,'R'].max()<=ref+1e-9
        save('bruteforce_k2',[dict(R_optimum=ref,**{f'{algo}_hit':int(((f.K==2)&(f.algoritma==algo)&f.layak&(f.R>=ref-1e-9)).sum()) for algo in ['DE','DEVNS']})])
        details=[]
        for (algo,k),g in f[f.layak].groupby(['algoritma','K']):
            r=g.sort_values(['R','seed'],ascending=[False,True]).iloc[0]; P=buat_problem(window('kasus_tetap'),int(k),**FEE)
            for ticker,lot,price in zip(P.tickers,map(int,r.lots.split(';')),P.harga_lot):
                if lot: details.append(dict(algoritma=algo,K=k,seed=r.seed,saham=ticker,lot=lot,lembar=lot*P.lot,nilai=lot*price,bobot=lot*price/P.D,biaya_beli=lot*price*P.biaya_beli))
        save('rincian_saham_lot',details)
        abl=[dict(**r,varian='Lengkap' if r['algoritma']=='DEVNS' else 'Tanpa VNS') for r in f[f.K.isin([7,10])].to_dict('records')]
        for n in (1,2,3):
            for r,*_ in run(f'tanpa N{n}',tasks(['DEVNS'],['kasus_tetap'],[7,10],seeds,{**prm,'neighborhoods':tuple(k for k in (1,2,3) if k!=n)})):
                abl.append(dict(**r,varian=f'Tanpa N{n}'))
        save('ablasi',abl)
        sens=[]
        for factor in (0,.5,1,2,4):
            rows=f[(f.algoritma=='DEVNS')&f.K.isin([5,7,10])&f.seed.isin(extra)].to_dict('records') if factor==1 else [r for r,*_ in run(f'biaya {factor}',tasks(['DEVNS'],['kasus_tetap'],[5,7,10],extra,prm,{**FEE,'biaya_beli':FEE['biaya_beli']*factor,'biaya_jual':FEE['biaya_jual']*factor}))]
            sens.extend(dict(**r,faktor=factor,biaya_beli_rp=r['beli']) for r in rows)
        save('sensitivitas_biaya',sens)
        c7=[]
        for label,fee,beta in [('C7 mati',{**FEE,'anggaran_biaya_jual':False},None),('C7a',FEE,None)]+[(f'C7a+C7b {b:.4f}',{**FEE,'batas_biaya':b},b) for b in (.006,.005,.004,.003,.002)]:
            rows=f[(f.algoritma=='DEVNS')&f.K.isin([7,10])&f.seed.isin(extra)].to_dict('records') if label=='C7a' else [r for r,*_ in run(label,tasks(['DEVNS'],['kasus_tetap'],[7,10],extra,prm,fee))]
            c7.extend(dict(**r,skenario=label,beta=beta,menggigit=bool(beta and r['total']>=.99*beta*config.D_UTAMA)) for r in rows)
        save('kendala_biaya_total',c7)
        comparisons=[]
        for (data,k),g in pd.concat([f,wf]).groupby(['data','K']):
            p=g.pivot(index='seed',columns='algoritma',values='R'); feasible=g.pivot(index='seed',columns='algoritma',values='layak'); both=feasible.all(axis=1); delta=(p.DEVNS-p.DE)[both]; wins=int((delta>1e-9).sum()); losses=int((delta< -1e-9).sum()); ties=len(delta)-wins-losses
            delta=delta.where(delta.abs()>1e-9,0); pv=float(wilcoxon(delta).pvalue) if len(delta) and (delta!=0).any() else (1. if len(delta) else np.nan)
            comparisons.append(dict(data=data,K=k,n=len(p),n_keduanya_layak=len(delta),menang=wins,seri=ties,kalah=losses,median_delta=float(delta.median()),p=pv))
        comp=pd.DataFrame(comparisons); comp['p_holm']=np.nan
        for group in (comp.data=='kasus_tetap',comp.data!='kasus_tetap'):
            idx=comp.loc[group&comp.p.notna(),'p'].sort_values().index; vals=comp.loc[idx,'p'].to_numpy(); comp.loc[idx,'p_holm']=np.minimum(1,np.maximum.accumulate(vals*np.arange(len(vals),0,-1)))
        save('statistik',comp); print('Selesai:',out,flush=True)
    finally:
        if pool: pool.shutdown()
if __name__=='__main__': main()
