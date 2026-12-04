"""Validate stored experimental artifacts independently of training execution."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from cache_rl import read_csv, paired_workload, dataset, run, QLearning, optimum


def source_hashes(path):
    # Raw and LF-normalised hashes, so CRLF checkouts on Windows still validate.
    data=Path(path).read_bytes()
    return {hashlib.sha256(data).hexdigest(),hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest()}


def tuple_tree(value):
    return tuple(tuple_tree(x) for x in value) if isinstance(value,list) else value


def validate(directory):
    out=Path(directory)
    meta=json.loads((out/'metadata.json').read_text(encoding='utf-8'))
    config=meta['config']
    rows=read_csv(out/'metrics.csv')
    workloads=read_csv(out/'workloads.csv')
    expected=config['seeds']*len(config['costs'])*2*config['test_episodes']*12
    assert len(rows)==expected, (len(rows),expected)
    split_sets=defaultdict(set)
    eval_sequences={}
    for row in workloads:
        assert len(row['ordered'])==len(row['shuffled'])==config['length']
        assert Counter(row['ordered'])==Counter(row['shuffled'])
        seed,episode=int(row['seed']),int(row['episode'])
        offset={'train':100_000_000,'validation':200_000_000,'test':300_000_000}[row['split']]
        pair=paired_workload(offset+seed*100_000+episode,config['length'])
        assert row['ordered']==''.join('ABC'[x] for x in pair[0])
        assert row['shuffled']==''.join('ABC'[x] for x in pair[1])
        split_sets[row['split']].update((row['ordered'],row['shuffled']))
        if row['split']=='test':
            for order,sequence in zip(['ordered','shuffled'],pair):
                eval_sequences[seed,episode,order]=sequence
    assert not (split_sets['train']&split_sets['test'] or split_sets['train']&split_sets['validation'] or split_sets['validation']&split_sets['test'])
    indexed={}
    for row in rows:
        condition=row['condition']; order,cost_name=condition.split('_',1); costs=config['costs'][cost_name]
        seed,episode=int(row['seed']),int(row['episode'])
        indexed[seed,episode,condition,row['policy']]=row
        assert float(row['mean_cost'])>=float(row['optimal_cost'])-1e-10
        assert abs(float(row['mean_cost'])-float(row['optimal_cost'])-float(row['gap']))<1e-9
        assert abs(float(row['total_cost'])/config['length']-float(row['mean_cost']))<1e-9
        if row['policy']!='Oracle':
            total=sum(int(row['misses_'+x])*costs[i] for i,x in enumerate('ABC'))
            assert total==int(row['total_cost'])
            assert total==sum(int(row['cost_'+x]) for x in 'ABC')
        else:
            assert optimum(eval_sequences[seed,episode,order],costs)==int(row['total_cost'])
    selections=read_csv(out/'selection.csv')
    for condition in {r['condition'] for r in rows}:
        for seed in {int(r['seed']) for r in rows}:
            for family in ['Q','Q_no_history','Frequency']:
                subset=[r for r in selections if r['condition']==condition and int(r['seed'])==seed and r['family']==family]
                selected=[r for r in subset if r['selected']=='True']
                assert len(selected)==1
                best=min(subset,key=lambda r:(float(r['validation_cost']),float(r['value'])))
                assert selected[0]==best
            # Replay each saved selected Q table on ALL held-out evaluation sequences.
            order,cost_name=condition.split('_',1); costs=config['costs'][cost_name]
            for family in ['Q','Q_no_history']:
                table=json.loads((out/'q_tables'/f'{condition}_{family}_seed{seed}.json').read_text(encoding='utf-8'))
                policy=QLearning(table['gamma'],table['with_history'])
                policy.q={(tuple_tree(e['state']),e['action']):e['value'] for e in table['entries']}
                for episode in range(config['test_episodes']):
                    sequence=eval_sequences[seed,episode,order]
                    m,_=run(policy,sequence,costs)
                    assert m['total_cost']==int(indexed[seed,episode,condition,family]['total_cost'])
    # Main and sensitivity use saved Q tables; original pilot predates serialization.
    result=dict(status='PASS',metric_rows=len(rows),workload_pairs=len(workloads),
                selected_q_replay_episodes=config['seeds']*len(config['costs'])*2*2*config['test_episodes'],
                source_matches=meta['source_sha256'] in source_hashes('cache_rl.py'))
    assert result['source_matches']
    (out/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--out',required=True)
    validate(parser.parse_args().out)
