"""Audit every pair's contributors and shared curriculum before training."""
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from dataset.prepare_origin import PATHS,V1,V2,OUT,KINDS,CONTRIBUTORS,NAMES,BAD_ZERO,write_json


def main():
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert protocol['samples_per_stage']==100000
    assert protocol['model']==str(PATHS.model)
    split=json.loads((V1/'split_definition.json').read_text())
    episodes=json.loads((V1/'episodes.json').read_text())
    ep2split={eid:s for s,ids in split.items() for eid in ids}
    assert len(ep2split)==len(episodes)==4093
    recs={s:set() for s in NAMES}
    for e in episodes:recs[ep2split[e['episode_index']]].update(e['recording_ids'])
    for a in NAMES:
        for b in NAMES:
            if a!=b:assert not recs[a]&recs[b]
    lookup=np.full(max(ep2split)+1,-1,np.int8)
    for eid,s in ep2split.items():lookup[eid]=NAMES.index(s)
    result=dict(recording_overlap=0,episode_counts={s:len(split[s]) for s in NAMES},types={})
    for kind in KINDS:
        root=V1 if kind in KINDS[:3] else V2
        total=Counter();bad=Counter()
        for path in sorted((root/f'pairs_{kind}_split').glob('*.parquet')):
            columns=[c for c in CONTRIBUTORS if c in pq.read_schema(path).names]
            table=pq.read_table(path,columns=columns+['pair_id','split'])
            expected=np.full(len(table),-2,np.int8)
            for col in columns:
                ids=table[col].to_numpy();valid=ids>=0
                assert (ids[valid]<len(lookup)).all()
                values=np.full(len(table),-2,np.int8);values[valid]=lookup[ids[valid]]
                assert (values[valid]>=0).all()
                conflict=valid & (expected!=-2) & (expected!=values)
                unset=valid & (expected==-2)
                expected[unset]=values[unset];expected[conflict]=-1
            actual=np.array([NAMES.index(s) if s in NAMES else -1 for s in table['split'].to_pylist()])
            assert (expected==actual).all(),path
            original=root/f'pairs_{kind}'/path.name
            original_ids=pq.read_table(original,columns=['pair_id'])
            assert original_ids['pair_id'].equals(table['pair_id'])
            total.update(table['split'].to_pylist())
            if kind=='mismatch_zero':
                mask=np.isin(table['pair_id'].to_numpy(),BAD_ZERO)
                bad.update(np.array(table['split'].to_pylist())[mask].tolist())
        sys.path.insert(0,str(root/'scripts'))
        if kind in KINDS[:3]:
            from reader import PairDataset
            cls=PairDataset
        else:
            from extended_reader import ExtendedPairDataset
            cls=ExtendedPairDataset
        for s in NAMES:
            reader=cls(root,kind=kind,decode_images=False,split=s)
            assert len(reader)==total[s]-(bad[s] if kind=='mismatch_zero' else 0)
            for p in [0,len(reader.files)-1]:
                tbl=reader._pair_table(p)
                assert set(tbl['split'].to_pylist())<={s}
                if kind=='mismatch_zero':assert not set(tbl['pair_id'].to_pylist()) & set(BAD_ZERO)
        result['types'][kind]=dict(counts=dict(total),excluded_degenerate_by_split=dict(bad))
        print(json.dumps(dict(kind=kind,passed=True,**result['types'][kind])),flush=True)
    result['manifests']={}
    for stage,weights in [(1,[60000,30000,10000]),(2,[25000,25000,50000])]:
        for s in ['train','val']:
            path=OUT/f'stage{stage}_{s}.parquet';table=pq.read_table(path)
            assert set(table['split'].to_pylist())=={s}
            counts=Counter(table['kind'].to_pylist())
            if s=='train':assert [counts[k] for k in KINDS[:3]]==weights
            keys=list(zip(table['kind'].to_pylist(),table['pair_id'].to_pylist()))
            assert len(keys)==len(set(keys))
            if s=='train':
                buckets=set(table.filter(__import__('pyarrow').compute.equal(table['kind'],'standard'))['gap_bucket'].to_pylist())
                assert buckets <= ({'long'} if stage==1 else {'short','medium'})
            result['manifests'][path.name]=dict(rows=len(table),counts=dict(counts),unique=True)
    result['protocol']=protocol
    result['passed']=True
    write_json(OUT/'validation.json',result)
    print('VALIDATION_PASSED',flush=True)


if __name__=='__main__':main()
