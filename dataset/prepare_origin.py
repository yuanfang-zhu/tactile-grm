"""Recording-group split, contributor-safe pair tagging, reproducible curricula."""
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from tactile_grm.config import load_project_paths

PATHS = load_project_paths()
V1 = PATHS.origin_dataset
V2 = PATHS.tactile_dataset
OUT = V1 / 'training_protocol_20261116'
SEED = 20261115
NAMES = ['train', 'val', 'test']
KINDS = ['standard', 'cross_easy', 'cross_hard', 'mismatch_replace',
         'mismatch_zero', 'mismatch_noise', 'hard_visual']
CONTRIBUTORS = ['reference_episode_id', 'before_episode_id', 'after_episode_id',
                'target_episode_id', 'donor_episode_id']
BAD_ZERO = [1070748,1081232,1170102,1170103,1179955,1179956,1496316,1536591]


def write_json(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2) + '\n')
    temp.replace(path)


def make_split(episodes):
    parent = {e['episode_index']: e['episode_index'] for e in episodes}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    owner = {}
    for e in episodes:
        if not e['recording_ids']:
            raise ValueError('Missing recording IDs')
        eid = e['episode_index']
        for rid in e['recording_ids']:
            if rid in owner:
                parent[find(eid)] = find(owner[rid])
            owner[rid] = eid
    grouped = defaultdict(list)
    for e in episodes:
        grouped[find(e['episode_index'])].append(e)
    groups = [grouped[k] for k in sorted(grouped)]
    tasks = sorted({e['task_index'] for e in episodes})
    ti = {t:i for i,t in enumerate(tasks)}
    vectors = np.zeros((len(groups),len(tasks)),dtype=np.int64)
    for g, eps in enumerate(groups):
        for e in eps:
            vectors[g,ti[e['task_index']]] += 1
    totals = vectors.sum(0)
    group_counts = (vectors > 0).sum(0)
    ratios = np.array([.7,.15,.15])
    targets = ratios[:,None] * totals[None,:]
    scales = np.maximum(targets, 3)
    def cost(counts):
        task_error = (((counts-targets)/scales)**2).sum()
        global_error = ((((counts.sum(1)/len(episodes))-ratios)/.01)**2).sum()
        # All tasks need train data; maximize feasible held-out task coverage.
        absent_train = (counts[0] == 0).sum() * 10000
        absent_holdout = ((counts[1:] == 0) & (group_counts[None,:] >= 3)).sum() * 100
        return task_error + global_error + absent_train + absent_holdout
    rng = np.random.default_rng(SEED)
    best = None
    for attempt in range(80):
        assignment = rng.choice(3,len(groups),p=ratios)
        counts = np.array([vectors[assignment == s].sum(0) for s in range(3)])
        score = cost(counts)
        for iteration in range(30):
            changed = False
            for g in rng.permutation(len(groups)):
                old = assignment[g]
                chosen, value = old, score
                for new in range(3):
                    if new == old: continue
                    counts[old] -= vectors[g]; counts[new] += vectors[g]
                    candidate = cost(counts)
                    counts[old] += vectors[g]; counts[new] -= vectors[g]
                    if candidate < value - 1e-9:
                        chosen, value = new, candidate
                if chosen != old:
                    counts[old] -= vectors[g]; counts[chosen] += vectors[g]
                    assignment[g] = chosen; score = value; changed = True
            if not changed: break
        if best is None or score < best[0]:
            best = (score, assignment.copy(), counts.copy())
    _, assignment, counts = best
    split = {name:[] for name in NAMES}
    recording_sets = {name:set() for name in NAMES}
    for g,eps in enumerate(groups):
        name = NAMES[assignment[g]]
        split[name].extend(e['episode_index'] for e in eps)
        for e in eps: recording_sets[name].update(e['recording_ids'])
    for a in NAMES:
        split[a].sort()
        for b in NAMES:
            if a != b: assert not recording_sets[a] & recording_sets[b]
    assert sum(map(len,split.values())) == len(episodes)
    assert (counts[0] > 0).all(), 'A task has no training episodes'
    audit = dict(seed=SEED,method='connected original recording groups; optimized task stratification',
                 episode_counts={k:len(v) for k,v in split.items()},
                 group_count=len(groups),recording_overlap=0,
                 per_task=[dict(task_index=t,recording_groups=int(group_counts[i]),
                                **{s:int(counts[j,i]) for j,s in enumerate(NAMES)})
                           for i,t in enumerate(tasks)])
    return split,audit


def tag(root,kind,ep2split):
    src = root / ('pairs_'+kind)
    dest = root / ('pairs_'+kind+'_split')
    dest.mkdir(exist_ok=True)
    counts = Counter()
    lookup = np.full(max(ep2split)+1,-1,np.int8)
    for eid,s in ep2split.items(): lookup[eid]=NAMES.index(s)
    for path in sorted(src.glob('*.parquet')):
        target = dest/path.name
        if target.exists():
            labels = pq.read_table(target,columns=['split'])['split'].to_pylist()
        else:
            table = pq.read_table(path)
            labels_idx = np.full(len(table),-2,np.int8)
            for col in CONTRIBUTORS:
                if col not in table.column_names: continue
                ids = table[col].to_numpy()
                valid = ids >= 0
                if (ids[valid] >= len(lookup)).any() or (lookup[ids[valid]] < 0).any():
                    raise ValueError('Unknown contributor episode')
                values = np.full(len(table),-2,np.int8)
                values[valid] = lookup[ids[valid]]
                conflict = valid & (labels_idx != -2) & (labels_idx != values)
                unset = valid & (labels_idx == -2)
                labels_idx[unset] = values[unset]
                labels_idx[conflict] = -1
            assert (labels_idx != -2).all()
            labels = np.array(NAMES+['cross'])[np.where(labels_idx < 0,3,labels_idx)].tolist()
            temp=target.with_suffix('.tmp')
            pq.write_table(table.append_column('split',pa.array(labels)),temp,
                           compression='zstd',row_group_size=65536)
            temp.replace(target)
        counts.update(labels)
    print(json.dumps(dict(kind=kind,counts=dict(counts))),flush=True)
    return dict(counts)


def manifest(stage,split,n,weights):
    rng=np.random.default_rng(SEED + stage*100 + NAMES.index(split))
    chunks=[];audit={}
    for kind,weight in zip(KINDS[:3],weights):
        filt=ds.field('split') == split
        if split == 'train' and kind == 'standard':
            filt = filt & (ds.field('gap_bucket').isin(['long'] if stage == 1 else ['short','medium']))
        dataset=ds.dataset(V1/('pairs_'+kind+'_split'),format='parquet')
        table=dataset.to_table(filter=filt)
        count=round(n*weight)
        if count > len(table): raise ValueError(f'Insufficient {kind}: {len(table)} < {count}')
        selected=table.take(pa.array(rng.choice(len(table),count,replace=False)))
        selected=selected.append_column('kind',pa.array([kind]*count))
        chunks.append(selected)
        audit[kind]=dict(eligible=len(table),sampled=count)
    merged=pa.concat_tables(chunks)
    merged=merged.take(pa.array(rng.permutation(len(merged))))
    assert set(merged['split'].to_pylist()) == {split}
    path=OUT/f'stage{stage}_{split}.parquet'
    pq.write_table(merged,path,compression='zstd')
    write_json(path.with_suffix('.json'),dict(stage=stage,split=split,total=len(merged),types=audit,
                                             replacement=False,seed=SEED+stage*100+NAMES.index(split)))


def main():
    OUT.mkdir(exist_ok=True)
    episodes=json.loads((V1/'episodes.json').read_text())
    split_path=V1/'split_definition.json'
    if split_path.exists():
        split=json.loads(split_path.read_text())
        assert (OUT/'split_audit.json').exists(), 'Existing split requires review'
    else:
        split,audit=make_split(episodes)
        write_json(OUT/'split_audit.json',audit)
        write_json(split_path,split)
        print(json.dumps(audit),flush=True)
    link=V2/'split_definition.json'
    if not link.exists(): link.symlink_to(split_path)
    ep2split={eid:s for s,ids in split.items() for eid in ids}
    audit={}
    for kind in KINDS:
        audit[kind]=tag(V1 if kind in KINDS[:3] else V2,kind,ep2split)
        write_json(OUT/'pair_split_counts.json',audit)
    manifest(1,'train',100000,[.6,.3,.1])
    manifest(2,'train',100000,[.25,.25,.5])
    for stage in [1,2]: manifest(stage,'val',3000,[1/3]*3)
    write_json(OUT/'protocol.json',dict(seed=SEED,experiments=['V+P','V+P+T'],
        samples_per_stage=100000,exclude_mismatch_zero_pair_ids=BAD_ZERO,
        model=str(PATHS.model),
        stage1_weights=[.6,.3,.1],stage2_weights=[.25,.25,.5],
        stage1_standard_buckets=['long'],stage2_standard_buckets=['short','medium'],
        same_manifests_for_both_modalities=True,success_assumed=True))
    (OUT/'PREPARATION_COMPLETE').write_text('all seven tagged; manifests ready\n')
    print('PREPARATION_COMPLETE',flush=True)


if __name__ == '__main__': main()
