"""Summarize held-out predictions and replay the same observations with uniform motion."""
import argparse
import csv
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from .belief import Belief, SHIFTS


def read_rows(files):
    for f in files:
        with f.open() as stream:
            yield from csv.DictReader(stream)


def paired(folder):
    uniform = np.ones(len(SHIFTS))/len(SHIFTS)
    curves = []
    for file in sorted(folder.glob('*_paired.npz')):
        with np.load(file) as archive:
            d = dict(archive)
        for ep in np.unique(d['episode']):
            ids = np.flatnonzero(d['episode']==ep)
            if ep%2:
                prior_ids = np.flatnonzero(d['episode']==ep-1)
                np.testing.assert_array_equal(d['action'][ids],d['action'][prior_ids])
                np.testing.assert_array_equal(d['before'][ids[0]],d['before'][prior_ids[0]])
                assert not np.array_equal(d['eval_before'][ids[0]],d['eval_before'][prior_ids[0]])
            def hit(b,pos):
                return int(np.array_equal(np.unravel_index(b.argmax(),b.shape),pos))
            state = Belief(d['initial'],d['before'][ids[0]])
            trajectory = [[hit(state.belief,d['eval_before'][ids[0]])]*3]
            for i in ids:
                state.predict(uniform)
                state.update(d['before'][i],d['after'][i],uniform)
                p = d['eval_after'][i]
                trajectory.append([hit(b,p) for b in (state.single,state.belief,d['belief'][i])])
            curves.append(trajectory)
    if not curves:
        return
    rates = np.mean(curves,axis=0)
    np.savetxt(folder/'paired_accuracy.csv',np.column_stack([np.arange(len(rates)),rates]),
               header='step,single,uniform,learned',delimiter=',',comments='',fmt='%.6f')
    fig = Figure(figsize=(9,4.6),tight_layout=True)
    ax = fig.subplots()
    for i,(name,color) in enumerate(zip(['Current view','History + uniform prior','History + learned prior'],
                                        ['#687788','#cc751b','#007c81'])):
        ax.plot(rates[:,i]*100,label=name,color=color,lw=2,marker=['.','x','o'][i],ms=4)
    ax.set(title=f'Identical starting views  /  {len(curves)//2} pairs',
           xlabel='Steps since spawn',ylabel='Location accuracy (%)',ylim=(0,105))
    ax.grid(axis='y',alpha=.2)
    ax.legend(loc='lower right')
    fig.savefig(folder/'paired.png',dpi=140)
    print('Single, uniform, learned',rates.mean(0),rates[-1])


def report(root):
    fields = 'single_hit location_hit motion_hit moved view_hit static_view_hit view_mae'.split()
    with (root/'metrics.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['domain','mode','steps',*fields])
        for domain in ['firered','poke']:
            for mode in ['zero','online','transfer','context','paired']:
                rows = list(read_rows(sorted((root/domain).glob(f'[0-9]*_{mode}.csv'))))
                if rows:
                    writer.writerow([domain,mode,len(rows),*[
                        round(np.mean([float(r[k]) for r in rows]),6) for k in fields]])
    for domain in ('firered','poke'):
        paired(root/domain)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[1]/'out'/'versions')
    report(parser.parse_args().out)
