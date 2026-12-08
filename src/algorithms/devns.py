"""Lot-aware memetic DE–VNS (v2): DE/rand/1/bin + bounded basic VNS."""

import time
import numpy as np
import config
from decoder import decode_batch, init_population
from fitness import Evaluator, deb_lebih_baik, deb_urut

DE_PARAM = dict(pop=100, F=0.1, CR=0.5, n_seed=None,
                interval=10, kuota_vns=200, batch_local=10)


def encode_lots(x, lots, P):
    """Encode intended lots with a small rounding margin; decoder is authoritative."""
    y = x.copy()
    n = P.n
    held = lots > 0
    # Fill unused selection slots using original key order, with zero raw weight.
    y[:n] = np.where(held, .75 + .24*x[:n], .24*x[:n])
    cost = lots * P.harga_lot * P.faktor_dana / P.D
    target = np.minimum(cost + np.where(held, 1e-10, 0), P.cap)
    total = target.sum()
    if total > 1:
        target /= total
        total = 1.
    y[n:2*n] = target
    y[-1] = 1-total
    return y


def lot_move(x, lots, P, rng, k):
    """N1: +/- one lot or funded transfer; N2/N3: one/two asset exchanges."""
    a = lots.copy()
    held = np.flatnonzero(a > 0)
    outside = np.flatnonzero(P.layak_beli & (a == 0))
    costs = P.harga_lot * P.faktor_dana
    if k == 1:
        mode = rng.integers(3)
        available = np.flatnonzero(P.layak_beli & ((a > 0) | (len(held) < P.K)))
        if mode == 0 and len(available):
            a[rng.choice(available)] += 1
        elif mode == 1 and len(held):
            a[rng.choice(held)] -= 1
        elif len(held) and len(available):
            i = rng.choice(held)
            jset = available[available != i]
            if not len(jset): return None
            j = rng.choice(jset)
            # Release enough lots to fund one lot of the receiving asset.
            free = max(0., P.D - a @ costs)
            release = max(1, int(np.ceil(max(0., costs[j]-free)/costs[i])))
            if release > a[i]: return None
            a[i] -= release
            a[j] += 1
        else: return None
    else:
        q = k-1
        if min(len(held),len(outside)) < q: return None
        for i,j in zip(rng.choice(held,q,replace=False),rng.choice(outside,q,replace=False)):
            a[j] = max(1, int(a[i]*costs[i]/costs[j]))
            a[i] = 0
    return encode_lots(x, a, P)


def vns(x, score, P, ev, rng, quota, batch, stats, neighborhoods=(1, 2, 3), events=None):
    """Shaking plus bounded lot-aware local search; all scored candidates count."""
    akhir = min(ev.budget, ev.n_eval + quota)
    idx, sukses = 0, 0
    while idx < len(neighborhoods) and ev.n_eval < akhir:
        k = neighborhoods[idx]
        before = ev.n_eval
        old = score
        same_before = stats["lot_sama"]
        accepted = False
        lots = decode_batch(x, P)[0][0]
        y = lot_move(x, lots, P, rng, k)
        if y is None:
            if events is not None:
                events.append(dict(N=k, eval_awal=before, eval_akhir=before, R_awal=old[0], R_akhir=old[0], viol_awal=old[2], viol_akhir=old[2], diterima=False, lot_sama=0, tersedia=False))
            idx += 1
            continue
        ly = decode_batch(y, P)[0][0]
        stats['kandidat_vns'] += 1
        stats['lot_sama'] += int(np.array_equal(lots, ly))
        r, s, v = (a[0] for a in ev.evaluate(y))
        sy = (r, s, v)
        m = min(batch, akhir - ev.n_eval)
        if m and 1 in neighborhoods:
            candidates = [lot_move(y, ly, P, rng, 1) for _ in range(m)]
            z = np.array([a for a in candidates if a is not None])
            if len(z):
                lz = decode_batch(z, P)[0]
                stats['kandidat_vns'] += len(z)
                stats['lot_sama'] += int(np.sum(np.all(lz == ly, axis=1)))
                rz, sz, vz = ev.evaluate(z)
                j = deb_urut(rz, vz)[0]
                if deb_lebih_baik(rz[j], vz[j], sy[0], sy[2]):
                    y, sy = z[j], (rz[j], sz[j], vz[j])
        if deb_lebih_baik(sy[0], sy[2], score[0], score[2]):
            x, score = y, sy
            sukses += 1
            accepted = True
            idx = 0
        else:
            idx += 1
        if events is not None:
            events.append(dict(N=k, eval_awal=before, eval_akhir=ev.n_eval, R_awal=old[0], R_akhir=score[0], viol_awal=old[2], viol_akhir=score[2], diterima=accepted, lot_sama=stats["lot_sama"]-same_before, tersedia=True))
    return x, score, sukses

def run(P, budget=config.BUDGET_EVAL, seed=0, trace=False, **kw):
    """Satu run dengan anggaran evaluasi persis 'budget', jika budget >= pop.

    Untuk setiap target, pilih tiga indeks berbeda; mutant = a+F*(b-c).
    Crossover binomial menjamin >=1 gen berasal dari mutant. Seleksi memakai Deb."""
    
    prm = {**DE_PARAM, **kw}
    pop_size = int(prm['pop'])
    F, CR = float(prm['F']), float(prm['CR'])
    if pop_size < 4 or budget < pop_size:
        raise ValueError('DE memerlukan pop >= 4 dan budget >= pop')
    if not (0 < F <= 2 and 0 <= CR <= 1):
        raise ValueError('Harus 0 < F <= 2 dan 0 <= CR <= 1')
    interval, quota, batch = (int(prm[k]) for k in ("interval", "kuota_vns", "batch_local"))
    if interval < 1 or quota < 0 or batch < 1:
        raise ValueError("Parameter VNS tidak valid")
    neighborhoods = tuple(prm.get("neighborhoods", (1, 2, 3)))
    if not neighborhoods or len(set(neighborhoods)) != len(neighborhoods) or not set(neighborhoods) <= {1,2,3}:
        raise ValueError("neighborhoods harus subset unik dari 1,2,3")
    record = bool(prm.get("trace_vns", False))
    events = [] if record else None
    calls = [] if record else None
    rng = np.random.default_rng(seed)
    rng_vns = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    generasi = panggilan = evaluasi_vns = perbaikan = 0
    stats = dict(kandidat_vns=0, lot_sama=0)
    ev = Evaluator(P, budget)
    start = time.perf_counter()
    n, d = pop_size, P.n_genes
    n_seed = config.n_semai(n) if prm['n_seed'] is None else int(prm['n_seed'])
    x = init_population(P, rng, n, n_seed=n_seed)
    R, sigma, viol = ev.evaluate(x)
    trace_data = {k: [] for k in ('R', 'sigma', 'viol', 'g0', 'kas', 'n_unik', 'lots_terbaik')} if trace else None

    def catat():
        if trace_data is None:
            return
        lots, _, kas = decode_batch(x, P)
        trace_data['R'].append(R.copy())
        trace_data['sigma'].append(sigma.copy())
        trace_data['viol'].append(viol.copy())
        trace_data['g0'].append(x[:, -1].copy())
        trace_data['kas'].append(kas.copy())
        trace_data['n_unik'].append(len({tuple(np.flatnonzero(l > 0)) for l in lots}))
        trace_data['lots_terbaik'].append(lots[deb_urut(R, viol)[0]].copy())

    catat()
    # Sisa anggaran dibagi dalam batch; mendukung budget yang tidak kelipatan pop.
    while ev.n_eval < budget:
        m = min(n, budget - ev.n_eval)
        # Sampling 3 donor tanpa pengembalian dan tanpa indeks target.
        # Untuk setiap target i, ambil 3 dari [0,n) \ {i} dengan permutation.
        scores = rng.random((m, n))
        scores[np.arange(m), np.arange(m)] = np.inf
        donors = np.argpartition(scores, kth=2, axis=1)[:, :3]
        a, b, c = donors.T
        mutant = np.clip(x[a] + F * (x[b] - x[c]), 0.0, 1.0)
        cross = rng.random((m, d)) < CR
        cross[np.arange(m), rng.integers(0, d, size=m)] = True
        trial = np.where(cross, mutant, x[:m])
        Rt, st, vt = ev.evaluate(trial)
        accept = deb_lebih_baik(Rt, vt, R[:m], viol[:m])
        idx = np.flatnonzero(accept)
        x[idx] = trial[idx]
        R[idx], sigma[idx], viol[idx] = Rt[idx], st[idx], vt[idx]
        generasi += 1
        if quota and generasi % interval == 0 and ev.n_eval < budget:
            j = deb_urut(R, viol)[0]
            sebelum = ev.n_eval
            old = (R[j], sigma[j], viol[j])
            local_events = [] if record else None
            x[j], (R[j], sigma[j], viol[j]), sukses = vns(
                x[j], (R[j], sigma[j], viol[j]), P, ev, rng_vns, quota, batch, stats, neighborhoods, local_events)
            panggilan += 1
            evaluasi_vns += ev.n_eval - sebelum
            perbaikan += sukses
            if record:
                calls.append(dict(panggilan=panggilan, generasi=generasi, eval_awal=sebelum, eval_akhir=ev.n_eval, R_awal=old[0], R_akhir=R[j], viol_awal=old[2], viol_akhir=viol[j], perbaikan=sukses))
                events.extend(dict(panggilan=panggilan, generasi=generasi, **e) for e in local_events)
        catat()

    result = ev.hasil(seed, time.perf_counter() - start)
    if trace:
        result.trace = {k: np.asarray(v) for k, v in trace_data.items()}
    result.vns_stats = dict(panggilan=panggilan, evaluasi_vns=evaluasi_vns,
                            evaluasi_de=ev.n_eval-evaluasi_vns, perbaikan=perbaikan, **stats)
    if record:
        result.vns_calls = calls
        result.vns_events = events
    return result
