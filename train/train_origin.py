"""DDP real-data trainer with deterministic repeated epochs over a manifest."""
import argparse
import contextlib
import datetime
import hashlib
import json
import math
import os
import shutil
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
    parser.add_argument('--grad-accum',type=int)
    parser.add_argument('--global-batch-size',type=int,default=512)
    parser.add_argument('--max-pixels',type=int,default=262144)
    parser.add_argument('--lr',type=float,help='Stage 1 learning rate for text/sensor modules')
    parser.add_argument('--vision-lr',type=float,default=5e-6)
    parser.add_argument('--language-lr',type=float,default=1e-5)
    parser.add_argument('--sensor-lr',type=float,default=1e-5)
    parser.add_argument('--weight-decay',type=float,default=0.1)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--seed',type=int,default=20261115)
    parser.add_argument('--max-steps',type=int)
    parser.add_argument('--max-hours', type=float, help="Stage wall-time budget, checked after each update")
    parser.add_argument('--min-steps',type=int)
    parser.add_argument('--warmup-steps',type=int)
    parser.add_argument('--warmup-ratio',type=float,default=0.03)
    parser.add_argument('--save-every',type=int,default=0)
    parser.add_argument('--eval-every',type=int,default=100)
    parser.add_argument('--early-stop-patience',type=int,default=3)
    parser.add_argument('--early-stop-min-delta',type=float,default=1e-4)
    parser.add_argument('--val-loss-samples',type=int,default=256)
    parser.add_argument('--generation-eval-samples',type=int,default=32)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.max_hours is not None and args.max_hours <= 0:
        parser.error('--max-hours must be positive')
    rank=int(os.environ.get('RANK',0));world=int(os.environ.get('WORLD_SIZE',1))
    local=int(os.environ.get('LOCAL_RANK',0));device=torch.device('cuda',local)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    if world>1:
        dist.init_process_group('nccl',timeout=datetime.timedelta(minutes=30),device_id=device)
    args.max_steps=args.max_steps or (1000 if args.stage==1 else 3000)
    args.min_steps=args.min_steps or (500 if args.stage==1 else 2000)
    if args.min_steps > args.max_steps:
        parser.error('--min-steps cannot exceed --max-steps')
    if min(args.batch_size,args.global_batch_size,args.max_steps,args.eval_every,
           args.early_stop_patience,args.val_loss_samples,args.generation_eval_samples) < 1:
        parser.error('batch sizes, steps, evaluation, patience and validation samples must be positive')
    if args.save_every < 0 or not 0 <= args.warmup_ratio < 1:
        parser.error('--save-every must be nonnegative and --warmup-ratio must be in [0,1)')
    micro_global=world*args.batch_size
    if args.grad_accum is None:
        if args.global_batch_size % micro_global:
            parser.error('world-size * --batch-size must divide --global-batch-size')
        args.grad_accum=args.global_batch_size//micro_global
    elif args.grad_accum < 1 or micro_global*args.grad_accum != args.global_batch_size:
        parser.error('--grad-accum must produce the requested global batch size')
    set_seed(args.seed)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    def log(record):
        if rank==0:
            record['time_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
            line=json.dumps(record)
            print(line,flush=True)
            with (out/'metrics.jsonl').open('a') as stream:stream.write(line+'\n')
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True,use_fast=False,
                                            max_pixels=args.max_pixels)
    model=TactileGRM.from_pretrained(args.model,processor,use_tactile=args.modality=='vpt',
                    dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True)
    if args.init_checkpoint:
        metadata=model.load_checkpoint(args.init_checkpoint, sensors_only=args.stage == 2)
        if args.stage==2 and metadata['stage'] != 1:
            raise ValueError('Stage 2 must initialize from a Stage 1 checkpoint')
    elif args.stage==2:raise ValueError('Stage 2 needs Stage 1 checkpoint')
    model.configure_stage(args.stage)
    model.to(device)
    model.backbone.language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={'use_reentrant':False})
    data=OriginPairs(args.manifest,'train',args.limit)
    val=OriginPairs(args.val_manifest,'val',32 if args.smoke else None)
    collator=GRMCollator(processor,use_tactile=args.modality=='vpt')
    sampler=DistributedSampler(data,num_replicas=world,rank=rank,shuffle=True,drop_last=True,
                               seed=args.seed)
    kwargs=dict(num_workers=args.workers,collate_fn=collator,pin_memory=True)
    if args.workers:kwargs.update(persistent_workers=True,multiprocessing_context='spawn',prefetch_factor=2)
    loader=DataLoader(data,batch_size=args.batch_size,sampler=sampler,drop_last=True,**kwargs)
    if not len(loader):raise ValueError('Training set is smaller than one distributed microbatch')
    val_kwargs=dict(kwargs,collate_fn=GRMCollator(processor,use_tactile=args.modality=='vpt',mode='evaluation'))
    loss_indices=list(range(min(len(val),args.val_loss_samples)))[rank::world]
    generation_indices=list(range(min(len(val),args.generation_eval_samples)))[rank::world]
    generation_loader=DataLoader(Subset(val,generation_indices),batch_size=1,**val_kwargs)
    loss_kwargs=dict(kwargs,collate_fn=GRMCollator(
        processor,use_tactile=args.modality=='vpt',mode='train'))
    loss_loader=DataLoader(Subset(val,loss_indices),batch_size=1,**loss_kwargs)

    seen=set()
    def collect(*modules):
        values=[]
        for module in modules:
            for parameter in module.parameters():
                if parameter.requires_grad and id(parameter) not in seen:
                    seen.add(id(parameter));values.append(parameter)
        return values
    parameter_groups=[]
    stage1_lr=args.lr or 1e-5
    if args.stage==2:
        for name,values,lr in [
                ('vision',collect(model.backbone.visual),args.vision_lr),
                ('language',collect(model.backbone.language_model,model.lm_head),args.language_lr),
                ('sensors',collect(model.pose_encoder,model.tactile_encoder),args.sensor_lr)]:
            if values:parameter_groups.append(dict(params=values,lr=lr,name=name))
    else:
        for name,values in [
                ('text_embedding',collect(model.backbone.get_input_embeddings(),model.lm_head)),
                ('sensors',collect(model.pose_encoder,model.tactile_encoder))]:
            if values:parameter_groups.append(dict(params=values,lr=stage1_lr,name=name))
    parameters=[p for group in parameter_groups for p in group['params']]
    expected={id(p) for p in model.parameters() if p.requires_grad}
    if {id(p) for p in parameters} != expected:
        raise RuntimeError('Optimizer parameter groups do not cover each trainable parameter exactly once')
    optimizer=torch.optim.AdamW(parameter_groups,weight_decay=args.weight_decay)
    steps=args.max_steps
    default_warmup=50 if args.stage==1 else math.ceil(args.warmup_ratio*steps)
    warmup=(args.warmup_steps if args.warmup_steps is not None else
            min(default_warmup,max(0,steps-1)))
    if not 0 <= warmup < steps:raise ValueError('Warmup must be in [0, max_steps)')
    def lr_factor(step):
        if warmup and step < warmup:return (step+1)/warmup
        if args.stage==1:return 1.0
        return .5*(1+math.cos(math.pi*(step-warmup)/max(1,steps-warmup)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
    wrapped=DDP(model,device_ids=[local],broadcast_buffers=False,find_unused_parameters=False) if world>1 else model
    config=dict(vars(args),world_size=world,samples=len(data),optimizer_steps=steps,
                global_batch=args.global_batch_size,
                manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
                trainable_parameters=sum(p.numel() for p in parameters),
                parameter_groups={g['name']:dict(lr=lr,parameters=sum(p.numel() for p in g['params']))
                                  for g,lr in zip(parameter_groups,scheduler.base_lrs)},
                warmup_steps=warmup,
                scheduler=('linear warmup then constant' if args.stage==1
                           else 'linear warmup then cosine decay to zero'),
                preprocessing=model.preprocessing_config)
    if rank==0:(out/'training_config.json').write_text(json.dumps(config,indent=2)+'\n')
    log(dict(event='initialized',**config))
    def evaluate(loss_batches,generation_batches):
        model.eval()
        stats=torch.zeros(8,device=device,dtype=torch.float64)
        with torch.no_grad():
            for batch in loss_batches:
                batch={k:v.to(device,non_blocking=True) for k,v in batch.items()}
                result=model(**batch)
                if not torch.isfinite(result.loss):raise RuntimeError('Nonfinite validation loss')
                stats[6]+=result.loss.double();stats[7]+=1
            for batch in generation_batches:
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
                    loss=(stats[6]/stats[7]).item() if stats[7] else None,
                    loss_samples=int(stats[7]),
                    error_metric_scope='valid_generations_only')
    def save(step,dest):
        if rank==0:
            model.save_checkpoint(dest,processor)
            (dest/'trainer_state.json').write_text(json.dumps(
                dict(step=step,scheduler=scheduler.state_dict()),indent=2)+'\n')
            (dest/'CHECKPOINT_COMPLETE').write_text('saved\n')
            (out/'latest_checkpoint.txt').write_text(str(dest)+'\n')
        if world>1:dist.barrier()
    def save_best(step):
        if rank==0:
            temporary=out/'.best-checkpoint.tmp'
            destination=out/'best-checkpoint'
            if temporary.exists():shutil.rmtree(temporary)
            model.save_checkpoint(temporary,processor)
            (temporary/'trainer_state.json').write_text(json.dumps(
                dict(step=step,scheduler=scheduler.state_dict()),indent=2)+'\n')
            (temporary/'CHECKPOINT_COMPLETE').write_text('saved\n')
            if destination.exists():shutil.rmtree(destination)
            temporary.replace(destination)
            (out/'best_checkpoint.txt').write_text(str(destination)+'\n')
            (out/'latest_checkpoint.txt').write_text(str(destination)+'\n')
        if world>1:dist.barrier()
    epoch=0;sampler.set_epoch(epoch);iterator=iter(loader);model.train()
    started=time.monotonic();max_step_seconds=0
    best_loss=float('inf');stale_evaluations=0;stopped_early=False;last_step=0
    for step in range(1,steps+1):
        last_step=step
        tick=time.monotonic();optimizer.zero_grad(set_to_none=True)
        loss=torch.zeros((),device=device)
        for micro in range(args.grad_accum):
            try:raw_batch=next(iterator)
            except StopIteration:
                epoch+=1;sampler.set_epoch(epoch);iterator=iter(loader);raw_batch=next(iterator)
            batch={k:v.to(device,non_blocking=True) for k,v in raw_batch.items()}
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
            embedding=model.backbone.get_input_embeddings().weight
            assert embedding.grad is not None and torch.isfinite(embedding.grad).all()
            assert embedding.grad.abs().sum().item()>0
            gradient_audit['text_embedding']=embedding.grad.abs().sum().item()
            if args.stage==1:
                assert all(p.grad is None for p in model.backbone.visual.parameters())
                embedding_id=id(embedding)
                assert all(p.grad is None for p in model.backbone.language_model.parameters()
                           if id(p)!=embedding_id)
            else:
                for name,module in [('vision',model.backbone.visual),
                                    ('language',model.backbone.language_model)]:
                    grads=[p.grad for p in module.parameters() if p.requires_grad]
                    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads)
                    assert sum(g.abs().sum().item() for g in grads)>0,f'No gradient: {name}'
                    gradient_audit[name]=sum(g.abs().sum().item() for g in grads)
            log(dict(event='gradient_audit',values=gradient_audit,
                     vision_frozen=args.stage==1,language_transformer_frozen=args.stage==1))
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        optimizer.step();scheduler.step()
        if world>1:dist.all_reduce(loss);loss/=world
        elapsed=time.monotonic()-tick;max_step_seconds=max(max_step_seconds,elapsed)
        if step<=5 or step%10==0:
            log(dict(event='train',step=step,samples_seen=step*config['global_batch'],
                     loss=loss.item(),grad_norm=float(norm),
                     learning_rates={g['name']:lr for g,lr in zip(parameter_groups,scheduler.get_last_lr())},
                     step_seconds=elapsed,elapsed_seconds=time.monotonic()-started,
                     peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3))
        if args.save_every and step%args.save_every==0:save(step,out/f'step-{step}')
        time_limit = False
        if args.max_hours is not None:
            expired = torch.tensor(time.monotonic()-started >= args.max_hours*3600, device=device)
            if world>1:dist.broadcast(expired,src=0)
            time_limit = bool(expired.item())
        if step%args.eval_every==0 or step==steps or time_limit:
            metrics=evaluate(loss_loader,generation_loader)
            log(dict(event='validation',step=step,**metrics))
            if metrics['loss'] < best_loss-args.early_stop_min_delta:
                best_loss=metrics['loss'];stale_evaluations=0
                save_best(step)
                log(dict(event='best_checkpoint',step=step,validation_loss=best_loss))
            else:
                stale_evaluations+=1
            if time_limit:
                log(dict(event='time_limit',step=step,max_hours=args.max_hours))
                break
            if step>=args.min_steps and stale_evaluations>=args.early_stop_patience:
                stopped_early=True
                log(dict(event='early_stop',step=step,best_validation_loss=best_loss,
                         stale_evaluations=stale_evaluations))
                break
    if args.save_every:
        final=out/f'step-{last_step}'
        if not (final/'CHECKPOINT_COMPLETE').exists():save(last_step,final)
    if rank==0:
        (out/'TRAINING_COMPLETE').write_text(json.dumps(dict(
            steps=last_step,max_steps=steps,samples=len(data),stopped_early=stopped_early,
            best_validation_loss=best_loss))+'\n')
    if world>1:dist.destroy_process_group()


if __name__=='__main__':main()
