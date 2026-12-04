"""Rebuild publication figures from CSV only; never retrains or evaluates policies."""
import argparse
import os
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).parent / '.deps'))
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).parent / '.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cache_rl import read_csv, mean_ci

POLICIES=['LRU','Frequency','Predictor','Q','Q_no_history','Oracle']
COLORS=['#68798d','#df9b28','#348e83','#5264c7','#b479b7','#444444']


def plots(directory):
    out=Path(directory)
    summary=read_csv(out/'summary.csv')
    seeds=read_csv(out/'seed_means.csv')
    conditions=['ordered_equal','shuffled_equal','ordered_weighted','shuffled_weighted']
    if any(r['condition']=='ordered_reversed' for r in summary):
        conditions=['ordered_reversed','shuffled_reversed']
    fig,axes=plt.subplots(1 if len(conditions)==2 else 2,2,figsize=(12,7),squeeze=False)
    for ax,c in zip(axes.flat,conditions):
        for i,(p,color) in enumerate(zip(POLICIES,COLORS)):
            row=next(r for r in summary if r['condition']==c and r['policy']==p)
            m,lo,hi=[float(row[k]) for k in ['mean_cost','ci_low','ci_high']]
            ax.bar(i,m,color=color,width=.7)
            ax.errorbar(i,m,yerr=[[m-lo],[hi-m]],color='black',capsize=4)
        ax.set_title(c.replace('_',' / ')); ax.set_xticks(range(6),['LRU','Freq-cost','Predictor','Q','Q w/o history','Oracle'],rotation=18,ha='right')
        ax.set_ylabel('Synthetic reload cost / request'); ax.set_ylim(bottom=0); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Policy costs: mean and 95% t CI across independent seeds\nOracle uses future requests: offline lower bound')
    fig.tight_layout(); save(fig,out,'figure1_policy_cost')

    cost_names=['equal','weighted'] if len(conditions)==4 else ['reversed']
    fig,axes=plt.subplots(1,len(cost_names),figsize=(6*len(cost_names),4.6),squeeze=False)
    for ax,cost in zip(axes.flat,cost_names):
        values=[]
        for order in ['ordered','shuffled']:
            pairs={}
            for r in seeds:
                if r['condition']==f'{order}_{cost}':
                    pairs.setdefault(r['seed'],{})[r['policy']]=float(r['mean_cost'])
            values.append([pairs[s]['Q_no_history']-pairs[s]['Q'] for s in sorted(pairs,key=int)])
        for a,b in zip(*values):
            ax.plot([0,1],[a,b],color='#9aabc5',alpha=.65,marker='o',ms=3)
        for i,vals in enumerate(values):
            m,lo,hi=mean_ci(vals)
            ax.errorbar(i,m,yerr=[[m-lo],[hi-m]],color='#172c59',capsize=7,fmt='o',ms=8,zorder=5)
        ax.axhline(0,color='black',lw=.8); ax.set_xticks([0,1],['Ordered','Shuffled'])
        ax.set_title(cost); ax.set_ylabel('Q w/o history − Q cost / request\nPositive = explicit history helps')
        ax.set_xlim(-.3,1.3); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Additional benefit of explicit two-request history\nLines: paired seeds; dark markers: mean and 95% t CI')
    fig.tight_layout(); save(fig,out,'figure2_history_benefit')

    fig,axes=plt.subplots(1 if len(conditions)==2 else 2,2,figsize=(12,7),squeeze=False)
    for ax,c in zip(axes.flat,conditions):
        base=[0]*5
        for model,color in zip('ABC',['#65a8cf','#edb95f','#ca6c79']):
            vals=[statistics.mean(float(r['cost_'+model]) for r in seeds if r['condition']==c and r['policy']==p) for p in POLICIES[:5]]
            ax.bar(range(5),vals,bottom=base,label=model,color=color)
            base=[a+b for a,b in zip(base,vals)]
        ax.set_title(c.replace('_',' / ')); ax.set_xticks(range(5),['LRU','Freq-cost','Predictor','Q','Q w/o history'],rotation=15,ha='right')
        ax.set_ylabel('Cumulative synthetic miss cost / episode'); ax.legend(ncol=3); ax.grid(axis='y',alpha=.2)
    fig.suptitle('Miss-cost decomposition by model (seed means, 500 requests)')
    fig.tight_layout(); save(fig,out,'figure3_miss_decomposition')

    curves=read_csv(out/'learning_curves.csv')
    fig,axes=plt.subplots(1 if len(conditions)==2 else 2,2,figsize=(12,7),squeeze=False)
    for ax,c in zip(axes.flat,conditions):
        for gamma in ['0.0','0.9','0.99']:
            rows=[r for r in curves if r['condition']==c and r['policy']=='Q' and r['gamma']==gamma]
            episodes=sorted({int(r['episode']) for r in rows})
            avgs=[statistics.mean(float(r['validation_cost']) for r in rows if int(r['episode'])==e) for e in episodes]
            ax.plot(episodes,avgs,marker='o',label='gamma='+gamma)
        ax.set_title(c); ax.set_xlabel('Training episodes'); ax.set_ylabel('Validation cost / request'); ax.legend(); ax.grid(alpha=.2)
    fig.tight_layout(); save(fig,out,'learning_curves')
    print('Wrote PNG and SVG figures to',out/'figures')


def save(fig,out,name):
    (out/'figures').mkdir(exist_ok=True)
    for extension in ['png','svg']:
        fig.savefig(out/'figures'/f'{name}.{extension}',dpi=170,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',required=True)
    plots(parser.parse_args().out)
