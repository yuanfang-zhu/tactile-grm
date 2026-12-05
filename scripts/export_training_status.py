"""Read-only, compact status snapshot for the two authorized experiments."""
import datetime
import json
import os
from collections import deque
from pathlib import Path
import subprocess
import argparse
from tactile_grm.config import load_project_paths


def records(path):
    if not path.exists():return []
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main():
    paths=load_project_paths()
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs-root',type=Path,
                        default=paths.experiment_root/'origin_20261116')
    args=parser.parse_args()
    runs=args.runs_root
    output=dict(captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                experiments={},smoke_tests={},
                gpu_status=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu',
                                                    '--format=csv,noheader'],text=True).strip().splitlines())
    for modality in ['vp','vpt']:
        directory=runs/modality
        launch=json.loads((directory/'launch.json').read_text())
        try:os.kill(launch['pid'],0);alive=True
        except ProcessLookupError:alive=False
        stages={}
        for stage in [1,2]:
            path=directory/f'stage{stage}'
            history=records(path/'metrics.jsonl')
            last=[r for r in history if r['event']=='train']
            checkpoint=path/'latest_checkpoint.txt'
            stages[str(stage)]=dict(complete=(path/'TRAINING_COMPLETE').exists(),
                latest_train=last[-1] if last else None,
                config=json.loads((path/'training_config.json').read_text()) if (path/'training_config.json').exists() else None,
                checkpoint=checkpoint.read_text().strip() if checkpoint.exists() else None,
                gradient_audit=[r for r in history if r['event']=='gradient_audit'])
            smoke=runs/f'smoke_{modality}'/f'stage{stage}'
            output['smoke_tests'][f'{modality}_stage{stage}']=dict(
                complete=(smoke/'TRAINING_COMPLETE').exists(),
                metrics=[r for r in records(smoke/'metrics.jsonl') if r['event']!='initialized'])
        output['experiments'][modality]=dict(controller_alive=alive,launch=launch,stages=stages)
    print(json.dumps(output,indent=2),flush=True)


if __name__=='__main__':main()
