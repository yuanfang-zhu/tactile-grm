"""Launch detached experiment controllers with explicit GPU ownership."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
from tactile_grm.config import PROJECT_ROOT, load_project_paths

PATHS=load_project_paths()
ROOT=PROJECT_ROOT
RUNS=PATHS.experiment_root/'origin_robobrain_monocular_full_v4'
PY=str(PATHS.python)
PROTOCOL=PATHS.protocol


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['smoke1','smoke2','train'])
    args=parser.parse_args()
    RUNS.mkdir(parents=True,exist_ok=True)
    if args.mode=='train':
        protocol=json.loads((PROTOCOL/'protocol.json').read_text())
        validation=json.loads((PROTOCOL/'validation.json').read_text())
        if protocol.get('samples_per_stage') != 100000 or protocol.get('model') != str(PATHS.model):
            raise RuntimeError('Regenerate the 100k RoboBrain manifests before training')
        if not validation.get('passed') or validation.get('protocol') != protocol:
            raise RuntimeError('Re-run dataset.validate_protocol for the current manifests')
        for mod in ['vp','vpt']:
            assert (RUNS/f'smoke_{mod}/stage2/TRAINING_COMPLETE').exists()
    records=[]
    for mod,gpus,port in [('vp','0,1,2,3',29616),('vpt','4,5,6,7',29617)]:
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpus,OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',
                 HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1')
        if args.mode=='train':
            output=RUNS/mod
            command=['bash',str(ROOT/'scripts/run_origin_experiment.sh'),mod,str(port),str(output),
                     str(PROTOCOL),PY]
        else:
            stage=1 if args.mode=='smoke1' else 2
            output=RUNS/f'smoke_{mod}'/f'stage{stage}'
            command=[PY,'-m','torch.distributed.run','--nnodes=1','--nproc_per_node=4',
                '--master_addr=127.0.0.1',f'--master_port={port}','--module','train.train_origin',
                '--modality',mod,'--stage',str(stage),'--manifest',str(PROTOCOL/f'stage{stage}_train.parquet'),
                '--val-manifest',str(PROTOCOL/f'stage{stage}_val.parquet'),'--output',str(output),
                '--limit','16','--smoke','--global-batch-size','8',
                '--max-steps','1','--min-steps','1','--eval-every','1',
                '--val-loss-samples','8']
            if stage==2:
                checkpoint=(RUNS/f'smoke_{mod}/stage1/best_checkpoint.txt').read_text().strip()
                command+=['--init-checkpoint',checkpoint]
        output.mkdir(parents=True,exist_ok=True)
        if (output/'launch.json').exists():raise RuntimeError(f'Already launched {output}')
        with (output/'console.log').open('a') as stream:
            proc=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                                  stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        record=dict(pid=proc.pid,command=command,gpus=gpus,
                    launched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        (output/'launch.json').write_text(json.dumps(record,indent=2)+'\n')
        records.append(record)
    print(json.dumps(records),flush=True)


if __name__=='__main__':main()
