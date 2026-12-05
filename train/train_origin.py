"""DDP real-data trainer. A manifest is one exact sample budget per phase."""
import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, Subset
from transformers import AutoProcessor, set_seed
from tactile_grm import TactileGRM, GRMCollator
from tactile_grm.config import load_project_paths
from tactile_grm.origin_data import OriginPairs
from tactile_grm.processing import parse_score


def main():
    paths=load_project_paths()
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',default=str(paths.model))
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--val-manifest',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--stage',type=int,choices=[1,2],required=True)
    parser.add_argument('--modality',choices=['vp','vpt'],required=True)
    parser.add_argument('--init-checkpoint')
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--grad-accum',type=int,default=2)
    parser.add_argument('--max-pixels',type=int,default=262144)
    parser.add_argument('--lr',type=float)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seed',type=int,default=20261115)
    parser.add_argument('--save-every',type=int,default=500)
    parser.add_argument('--eval-every',type=int,default=1000)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1))
    local=int(os.environ.get('LOCAL_RANK',0));device=torch.device('cuda',local)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    if world>1:dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30))
    set_seed(args.seed)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    def log(record):
        if rank==0:
            record['time_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
            line=json.dumps(record)
            print(line,flush=True)
            with (out/'metrics.jsonl').open('a') as stream:stream.write(line+'\n')
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True,max_pixels=args.max_pixels)
    model=TactileGRM.from_pretrained(args.model,processor,use_tactile=args.modality=='vpt',
                    dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
    if args.init_checkpoint:model.load_checkpoint(args.init_checkpoint)
    elif args.stage==2:raise ValueError('Stage 2 needs Stage 1 checkpoint')
    model.configure_stage(args.stage)
    model.to(device)
    model.backbone.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={'use_reentrant':False})
    data=OriginPairs(args.manifest,'train',args.limit)
    val=OriginPairs(args.val_manifest,'val',32 if args.smoke else None)
    if len(data) % (world*args.batch_size*args.grad_accum):
        raise ValueError('Exact sample budget must divide global optimizer batch')
    collator=GRMCollator(processor,use_tactile=args.modality=='vpt')
    sampler=DistributedSampler(data,num_replicas=world,rank=rank,shuffle=False,drop_last=False)
    kwargs=dict(num_workers=args.workers,collate_fn=collator,pin_memory=True)
    if args.workers:kwargs.update(persistent_workers=True,multiprocessing_context='spawn',prefetch_factor=2)
    loader=DataLoader(data,batch_size=args.batch_size,sampler=sampler,**kwargs)
    # Nonoverlapping exact validation shards; no DistributedSampler padding.
    val_indices=list(range(rank,len(val),world))
    val_kwargs=dict(kwargs,collate_fn=GRMCollator(processor,use_tactile=args.modality=='vpt',mode='evaluation'))
    val_loader=DataLoader(Subset(val,val_indices),batch_size=1,**val_kwargs)
    quick_loader=DataLoader(Subset(val,val_indices[:math.ceil(256/world)]),batch_size=1,**val_kwargs)
    parameters=[p for p in model.parameters() if p.requires_grad]
    lr=args.lr or (1e-4 if args.stage==1 else 2e-5)
    optimizer=torch.optim.AdamW(parameters,lr=lr)
    steps=len(loader)//args.grad_accum
    warmup=max(1,int(.03*steps))
    def lr_factor(step):
        if step < warmup:return (step+1)/warmup
        return .1+.9*.5*(1+math.cos(math.pi*(step-warmup)/max(1,steps-warmup)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
    wrapped=DDP(model,device_ids=[local],broadcast_buffers=False,find_unused_parameters=False) if world>1 else model
    config=dict(vars(args),world_size=world,samples=len(data),optimizer_steps=steps,
                global_batch=world*args.batch_size*args.grad_accum,
                manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                trainable_parameters=sum(p.numel() for p in parameters),
                warmup_steps=warmup,scheduler='cosine to 0.1; 3% linear warmup',
                preprocessing=model.preprocessing_config)
    if rank==0:(out/'training_config.json').write_text(json.dumps(config,indent=2)+'\n')
    log(dict(event='initialized',**config))
    def evaluate(which):
        model.eval()
        stats=torch.zeros(6,device=device,dtype=torch.float64)
        with torch.no_grad():
            for batch in which:
                batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
                labels=batch.pop('target_hop')
                texts=processor.tokenizer.batch_decode(model.generate(**batch),skip_special_tokens=True)
                for text,label in zip(texts,labels.tolist()):
                    stats[5]+=1
                    try: score=parse_score(text)
                    except ValueError: continue
                    diff=score-label
                    stats[0]+=diff*diff;stats[1]+=abs(diff);stats[4]+=1
                    if abs(label)>1e-8:
                        stats[2]+=int((score>0)-(score<0)==(label>0)-(label<0));stats[3]+=1
        if world>1:dist.all_reduce(stats)
        model.train()
        return dict(mse=(stats[0]/stats[4]).item() if stats[4] else None,
                    mae=(stats[1]/stats[4]).item() if stats[4] else None,
                    sign_accuracy=(stats[2]/stats[3]).item() if stats[3] else None,
                    n=int(stats[5]),n_valid=int(stats[4]),invalid_outputs=int(stats[5]-stats[4]),
                    valid_score_rate=(stats[4]/stats[5]).item() if stats[5] else None,
                    error_metric_scope='valid_generations_only')
    def save(step):
        if rank==0:
            dest=out/f'step-{step}'
            model.save_checkpoint(dest,processor)
            torch.save(dict(step=step,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict()),dest/'trainer_state.pt')
            (dest/'CHECKPOINT_COMPLETE').write_text('saved\n')
            (out/'latest_checkpoint.txt').write_text(str(dest)+'\n')
        if world>1:dist.barrier()
    iterator=iter(loader);model.train()
    started=time.monotonic();max_step_seconds=0
    for step in range(1,steps+1):
        tick=time.monotonic();optimizer.zero_grad(set_to_none=True)
        loss=torch.zeros((),device=device)
        for micro in range(args.grad_accum):
            batch={k:v.to(device,non_blocking=True) for k,v in next(iterator).items()}
            sync=wrapped.no_sync() if world>1 and micro<args.grad_accum-1 else contextlib.nullcontext()
            with sync:
                result=wrapped(**batch)
                if not torch.isfinite(result.loss):raise RuntimeError('Nonfinite loss')
                (result.loss/args.grad_accum).backward()
                loss+=result.loss.detach()/args.grad_accum
        if step==1:
            gradient_audit={}
            for name,module in [('pose',model.pose_encoder),('tactile',model.tactile_encoder)]:
                grads=[p.grad for p in module.parameters() if p.requires_grad]
                if name=='tactile' and args.modality=='vp':
                    assert not grads
                else:
                    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
                    assert sum(g.abs().sum().item() for g in grads)>0,f'No gradient: {name}'
                gradient_audit[name]=sum(g.abs().sum().item() for g in grads)
            assert all(p.grad is None for p in model.backbone.visual.parameters())
            assert all(p.grad is None for p in model.lm_head.parameters())
            if args.stage==2:
                lora=[p.grad for n,p in model.backbone.named_parameters() if p.requires_grad]
                assert lora and all(g is not None and torch.isfinite(g).all() for g in lora)
                assert sum(g.abs().sum().item() for g in lora)>0
                gradient_audit['lora']=sum(g.abs().sum().item() for g in lora)
            log(dict(event='gradient_audit',values=gradient_audit,vision_frozen=True))
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        optimizer.step();scheduler.step()
        if world>1:dist.all_reduce(loss);loss/=world
        elapsed=time.monotonic()-tick;max_step_seconds=max(max_step_seconds,elapsed)
        if step<=5 or step%10==0:
            log(dict(event='train',step=step,samples_seen=step*config['global_batch'],
                     loss=loss.item(),grad_norm=float(norm),lr=scheduler.get_last_lr()[0],
                     step_seconds=elapsed,elapsed_seconds=time.monotonic()-started,
                     peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3))
        if step%args.save_every==0 or step==steps:save(step)
        if step%args.eval_every==0 or step==steps:
            log(dict(event='validation',step=step,**evaluate(val_loader if step==steps else quick_loader)))
    if rank==0:
        (out/'TRAINING_COMPLETE').write_text(json.dumps(dict(steps=steps,samples=len(data)))+'\n')
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
