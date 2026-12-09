import numpy as np
import pytest
from algorithms import de, devns
from data import buat_problem, muat_jendela
from decoder import decode, bobot_target

@pytest.mark.parametrize('K,D,fee', [(2,5e6,False),(7,5e6,True),(10,20e6,True),(10,100e6,True)])
def test_devns_constraints(K,D,fee):
    kw = dict(biaya_beli=.0019, biaya_jual=.0039, anggaran_biaya_jual=True,batas_biaya=.005) if fee else {}
    P = buat_problem(muat_jendela('kasus_tetap'), K,D=D,**kw)
    a = devns.run(P,budget=1253,pop=20,interval=2,seed=4,trace=True)
    b = devns.run(P,budget=1253,pop=20,interval=2,seed=4)
    assert a.n_eval == 1253 and a.vns_stats == b.vns_stats
    assert a.vns_stats['evaluasi_vns'] > 0
    assert a.R == b.R and np.array_equal(a.lots,b.lots)
    assert np.array_equal(a.lots,decode(a.x,P)[0])
    v = a.lots*P.harga_lot
    assert a.feasible and a.sigma <= P.sigma_max + 1e-9
    assert (a.lots>=0).all() and (a.lots>0).sum()<=K
    assert (v/P.D<=P.cap+1e-9).all()
    assert (v*P.faktor_dana).sum()<=P.D+1e-6
    if fee: assert (v*P.faktor_biaya).sum()<=P.batas_biaya*P.D+1e-6
    h = np.array([r for _,r in a.history]); h=h[np.isfinite(h)]
    assert (np.diff(h)>=-1e-12).all()

def test_disabled_matches_de():
    P=buat_problem(muat_jendela('jendela_1'),7)
    kw=dict(pop=20,F=.1,CR=.5,budget=753,seed=3)
    a=de.run(P,**kw); b=devns.run(P,kuota_vns=0,**kw)
    assert a.R==b.R and np.array_equal(a.x,b.x) and a.history==b.history

def test_lot_neighborhoods():
    from problem import Problem
    P = Problem(mu=np.full(6,.1),cov=np.eye(6)*.01,price=np.full(6,1000.),D=5e6,K=3,sigma_max=.3)
    rng=np.random.default_rng(1)
    lots=np.array([3,4,5,0,0,0]); x=devns.encode_lots(rng.random(P.n_genes),lots,P)
    assert np.array_equal(decode(x,P)[0],lots)
    for k in (1,2,3):
        y=devns.lot_move(x,lots,P,rng,k)
        actual=decode(y,P)[0]
        assert not np.array_equal(actual,lots)
        if k>1: assert np.count_nonzero((actual>0)!=(lots>0))==2*(k-1)


def test_vns_audit_counts():
    P=buat_problem(muat_jendela('kasus_tetap'),7)
    r=devns.run(P,budget=1253,pop=20,interval=2,seed=4)
    s=r.vns_stats
    assert s['kandidat_vns']==s['evaluasi_vns']
    assert 0<=s['lot_sama']<=s['kandidat_vns']
    assert s['evaluasi_de']+s['evaluasi_vns']==r.n_eval


def test_runner_devns_terpilih():
    import runner
    from parameter import kw_terpilih
    P = buat_problem(muat_jendela('kasus_tetap'), 7)
    kw = kw_terpilih('DEVNS', runner.BERKAS_DEVNS)
    assert kw['interval'] > 0 and kw['kuota_vns'] > 0
    a = runner.jalankan(runner.nama_metode('DEVNS', True), P, [0])[0]
    b = devns.run(P, seed=0, **kw)
    assert a.R == b.R and np.array_equal(a.lots, b.lots)
    assert a.n_eval == a.vns_stats['evaluasi_de'] + a.vns_stats['evaluasi_vns']

@pytest.mark.parametrize('seed', [0, 4])
def test_trace_vns_invariant(seed):
    P=buat_problem(muat_jendela('kasus_tetap'),7,biaya_beli=.001933,biaya_jual=.003933,anggaran_biaya_jual=True)
    kw=dict(budget=2000,pop=20,interval=2,seed=seed)
    a=devns.run(P,**kw); b=devns.run(P,trace_vns=True,**kw)
    assert a.R==b.R and np.array_equal(a.x,b.x) and a.history==b.history and a.vns_stats==b.vns_stats
    assert len(b.vns_calls)==b.vns_stats['panggilan']
    assert sum(e['eval_akhir']-e['eval_awal'] for e in b.vns_events)==b.vns_stats['evaluasi_vns']
    assert sum(e['diterima'] for e in b.vns_events)==b.vns_stats['perbaikan']
    assert sum(e['lot_sama'] for e in b.vns_events)==b.vns_stats['lot_sama']

@pytest.mark.parametrize('excluded',[1,2,3])
def test_ablasi_neighborhood(excluded):
    P=buat_problem(muat_jendela('kasus_tetap'),7)
    r=devns.run(P,budget=1253,pop=20,interval=2,seed=4,trace_vns=True,neighborhoods=tuple(k for k in (1,2,3) if k!=excluded))
    assert r.n_eval==1253 and r.feasible
    assert all(e['N']!=excluded for e in r.vns_events)
