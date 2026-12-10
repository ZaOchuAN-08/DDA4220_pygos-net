"""B-only engineering checks. No validation/test selection or formal training."""
import argparse
import csv
import gc
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time

import numpy as np
from PIL import Image
import torch
from pygosnet.models import PygosNet
from pygosnet.models.initialization import load_shared_initialization, file_sha256
from pygosnet.data.density import make_density_targets
from pygosnet.data.transforms import image_to_tensor
from pygosnet.losses import CombinedLoss


def select_device(requested="auto"):
    """Select a device for B diagnostics without changing the shared Trainer."""
    if requested == "auto":
        requested = ("cuda" if torch.cuda.is_available() else
                     "mps" if torch.backends.mps.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable.")
    return torch.device(requested)


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def seed(value=42):
    random.seed(value); np.random.seed(value); torch.manual_seed(value)


def sync(device):
    if device.type == 'cuda': torch.cuda.synchronize(device)
    elif device.type == 'mps': torch.mps.synchronize()


def release(device):
    gc.collect()
    if device.type == 'cuda': torch.cuda.empty_cache()
    elif device.type == 'mps': torch.mps.empty_cache()


def model_for(args, use_dcb, device):
    model = PygosNet(use_dcb=use_dcb, pretrained=False)
    load_shared_initialization(model, args.initialization)
    return model.to(device)


def environment(args, device):
    root = args.project_root
    return {'device': str(device), 'platform': platform.platform(), 'torch': str(torch.__version__),
            'cuda_available': torch.cuda.is_available(), 'mps_available': torch.backends.mps.is_available(),
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else ('Apple GPU' if device.type == 'mps' else None),
            'seed': 42, 'threads': args.threads, 'dtype': 'float32',
            'initialization_sha256': file_sha256(args.initialization),
            'base_commit': subprocess.check_output(['git','rev-parse','HEAD'], cwd=root, text=True).strip(),
            'checker_sha256': file_sha256(__file__), 'formal_experiment': False}


def audit(args, device):
    entries = []
    for use_dcb in (False, True):
        seed(); model = model_for(args, use_dcb, device).eval()
        entry = {'variant': 'plus_dcb' if use_dcb else 'baseline',
                 'parameters': sum(p.numel() for p in model.parameters()), 'outputs': []}
        for height, width in ((256,256),(448,448),(256,448)):
            with torch.no_grad(): result = model.predict(torch.zeros(1,3,height,width,device=device))
            assert result['density'].shape == (1,1,height//8,width//8)
            assert all(torch.isfinite(v).all() for v in result.values())
            assert (result['density'] >= 0).all()
            assert torch.equal(result['segmentation'], result['segmentation_logits'].sigmoid())
            torch.testing.assert_close(result['count'], result['density_masked'].sum((1,2,3)))
            entry['outputs'].append({'input': [1,3,height,width], 'density': list(result['density'].shape),
                                     'finite': True, 'nonnegative_density': True})
        if use_dcb:
            entry['dilations'] = [list(b[0].dilation) for b in model.context.branches]
            entry['branch_channels'] = [b[0].out_channels for b in model.context.branches]
            entry['projection_channels'] = model.context.project[0].out_channels
        entries.append(entry)
        del model, result; release(device)
    dump(args.output_dir/'model_audit.json', {'environment': environment(args,device), 'models': entries,
        'input_requirement': 'RGB; H and W divisible by 16 and >=16',
        'training_outputs': ['density','segmentation','segmentation_logits'],
        'inference_additions': ['density_masked','count'],
        'feature_gate': '1 if S>=0.5 else 0.1', 'output_mask': 'D*(S>=0.5)',
        'density_gradient_to_segmentation_through_gate': False})
    print('Model audit passed.', flush=True)


def benchmark(args, device):
    entries=[]
    for use_dcb in (False, True):
        seed(); model=model_for(args,use_dcb,device).eval()
        x=torch.zeros(1,3,448,448,device=device)
        macs=[0]
        def hook(module, inputs, output):
            macs[0]+=output.numel()*(module.in_channels//module.groups)*module.kernel_size[0]*module.kernel_size[1]
        handles=[m.register_forward_hook(hook) for m in model.modules() if isinstance(m,torch.nn.Conv2d)]
        with torch.no_grad(): model.predict(x)
        for h in handles:h.remove()
        with torch.no_grad():
            for _ in range(args.warmup): model.predict(x)
            sync(device)
            if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
            times=[]
            for _ in range(args.repeats):
                sync(device);start=time.perf_counter();model.predict(x);sync(device)
                times.append((time.perf_counter()-start)*1000)
        entries.append({'variant':'plus_dcb' if use_dcb else 'baseline',
            'parameters':sum(p.numel() for p in model.parameters()), 'conv_macs_per_image':macs[0],
            'median_ms':float(np.median(times)), 'p10_ms':float(np.quantile(times,.1)),
            'p90_ms':float(np.quantile(times,.9)), 'raw_ms':times,
            'cuda_peak_allocated_bytes':torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,
            'mps_live_allocated_bytes_after_forward':torch.mps.current_allocated_memory() if device.type=='mps' else None})
        del model,x;release(device)
    dump(args.output_dir/'benchmark.json',{'environment':environment(args,device),'input':[1,3,448,448],
        'operation':'model.eval(); no_grad(); model.predict()','warmup':args.warmup,'repeats':args.repeats,
        'notes':'Synthetic RGB input. Conv MACs exclude activation, pool, interpolation, concat and masking. MPS live allocation is not peak memory. These are local engineering timings, not RTX4050 results.',
        'models':entries})
    print('Benchmark complete.',flush=True)


def fixed_samples(args):
    manifest=args.project_root/'data/splits/train.jsonl'
    rows=[json.loads(s) for s in manifest.read_text().splitlines() if s.strip()]
    # Deterministic examples from three nonempty count ranges and one empty tile.
    choices=[]
    for low,high in ((1,100),(101,500),(501,1000),(0,0)):
        candidates=sorted([r for r in rows if low<=r['count']<=high],key=lambda r:(r['count'],r['image_path']))
        if not candidates:raise ValueError(f'Missing fitting range {low}-{high}')
        choices.append(candidates[len(candidates)//2])
    samples=[];records=[]
    for row in choices:
        with Image.open(args.project_root/row['image_path']) as im: image=im.convert('RGB')
        if row['points']:
            center=np.median(np.asarray(row['points']),axis=0)
            left=max(0,min(image.width-256,int(center[0])-128));top=max(0,min(image.height-256,int(center[1])-128))
        else:left=top=96
        points=[(x-left,y-top) for x,y in row['points'] if left<=x<left+256 and top<=y<top+256]
        crop=image.crop((left,top,left+256,top+256))
        d,s=make_density_targets(points,height=256,width=256,sigma=4,stride=8,support_threshold=.001)
        assert abs(float(d.sum())-len(points))<.001
        samples.append({'image':image_to_tensor(crop).unsqueeze(0),
                        'density':torch.from_numpy(d[None,None]),'seg_mask':torch.from_numpy(s[None,None]),
                        'structural_mask':torch.from_numpy(s[None,None]),'count':len(points)})
        records.append({'image_path':row['image_path'],'image_id':row['image_id'],
                        'crop_xywh':[left,top,256,256],'retained_count':len(points)})
    dump(args.output_dir/'fit_samples.json',{'split':'train only','manifest_sha256':file_sha256(manifest),
         'augmentation':'fixed crops, no horizontal flips','samples':records})
    return samples


def gradients(model):
    result={}
    for name in ('encoder','context','density_head','segmentation_head'):
        gs=[p.grad for p in getattr(model,name).parameters() if p.grad is not None]
        if any(not torch.isfinite(g).all().item() for g in gs):raise RuntimeError(f'Nonfinite {name} gradient')
        result[name]=math.sqrt(sum(g.detach().square().sum().item() for g in gs))
    return result


def fit(args,device):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    samples=fixed_samples(args);summaries=[]
    for use_dcb in (False,True):
        if ('plus_dcb' if use_dcb else 'baseline') not in args.variants: continue
        seed();model=model_for(args,use_dcb,device)
        criterion=CombinedLoss(use_hard_negative=False).to(device)
        optimizer=torch.optim.Adam(model.parameters(),lr=1e-5,weight_decay=1e-4)
        batches=[{k:v.to(device) if torch.is_tensor(v) else v for k,v in b.items()} for b in samples]
        def measure(step):
            model.eval();totals=[];raw=[];masked=[];alive=[]
            with torch.no_grad():
                for b in batches:
                    o=model.predict(b['image']);totals.append(criterion(o,b)['total'].item())
                    raw.append(o['density'].sum().item());masked.append(o['count'].item())
                    alive.append((o['density']>0).float().mean().item())
            gt=[b['count'] for b in batches]
            return {'step':step,'mean_loss':float(np.mean(totals)),
                'raw_train_mae':float(np.mean(np.abs(np.array(raw)-gt))),
                'masked_train_mae':float(np.mean(np.abs(np.array(masked)-gt))),
                'mean_positive_density_fraction':float(np.mean(alive)),
                'raw_counts':raw,'masked_counts':masked,'true_counts':gt}
        history=[measure(0)];grad_records=[]
        for step in range(1,args.steps+1):
            model.train();optimizer.zero_grad(set_to_none=True);sample_counts=[]
            for substep in range(args.accumulation_steps):
                b=batches[((step-1)*args.accumulation_steps+substep)%len(batches)]
                sample_counts.append(b['count'])
                losses=criterion(model(b['image']),b)
                if not torch.isfinite(losses['total']).item():raise RuntimeError('Nonfinite fitting loss')
                (losses['total']/args.accumulation_steps).backward()
            if step==1 or step==args.steps:grad_records.append({'step':step,'sample_counts':sample_counts,'gradient_l2':gradients(model)})
            optimizer.step()
            if step%20==0 or step==args.steps:
                m=measure(step);history.append(m)
                print(f"{'DCB' if use_dcb else 'Baseline'} step {step}/{args.steps}: loss={m['mean_loss']:.5f}, fixed-crop MAE={m['masked_train_mae']:.2f}",flush=True)
        variant='plus_dcb' if use_dcb else 'baseline'
        with (args.output_dir/f'fit_{variant}.csv').open('w',newline='') as f:
            fields=['step','mean_loss','raw_train_mae','masked_train_mae','mean_positive_density_fraction']
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            writer.writerows({k:r[k] for k in fields} for r in history)
        final=history[-1];initial=history[0]
        entry={'variant':variant,'history':history,'gradient_checks':grad_records,
            'loss_decreased':final['mean_loss']<initial['mean_loss'],
            'loss_reduction_fraction':1-final['mean_loss']/initial['mean_loss'],
            'small_sample_count_fit_mae_below_5':final['masked_train_mae']<5,
            'density_bias_changed_for_check':False}
        summaries.append(entry)
        del model,optimizer,batches,criterion;release(device)
    report={'environment':environment(args,device),'steps_per_model':args.steps,
            'optimizer':'Adam lr=1e-5 weight_decay=1e-4','physical_batch_size':1,
            'effective_batch_size':args.accumulation_steps,'sample_presentations_per_model':args.steps*args.accumulation_steps,
            'loss':'CombinedLoss; use_hard_negative=False; structural + 0.1 segmentation',
            'scope':'4 fixed training crops only. No validation/test images, no augmentation, no formal checkpoint. Counts describe training fit only.',
            'models':summaries}
    dump(args.output_dir/'fit_summary.json',report)
    fig,axes=plt.subplots(1,2,figsize=(10,3.8))
    for m in summaries:
        h=m['history'];x=[r['step'] for r in h]
        axes[0].plot(x,[r['mean_loss'] for r in h],label=m['variant'])
        axes[1].plot(x,[r['masked_train_mae'] for r in h],label=m['variant'])
    for ax in axes:ax.set_xlabel('Optimizer steps');ax.grid(alpha=.2);ax.legend()
    axes[0].set_ylabel('Mean training loss');axes[1].set_ylabel('Fixed-crop count MAE')
    fig.suptitle('Engineering fit on four fixed training crops; not validation accuracy')
    fig.tight_layout();fig.savefig(args.output_dir/'fit_curves.png',dpi=180);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['audit','benchmark','fit'],required=True)
    p.add_argument('--initialization',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    p.add_argument('--accumulation-steps',type=int,default=1)
    p.add_argument('--variants',nargs='+',choices=['baseline','plus_dcb'],default=['baseline','plus_dcb'])
    p.add_argument('--steps',type=int,default=80);p.add_argument('--warmup',type=int,default=10)
    p.add_argument('--repeats',type=int,default=30);p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    if min(args.steps,args.repeats,args.threads,args.accumulation_steps)<1 or args.warmup<0:p.error('Positive steps/repeats/threads and nonnegative warmup required')
    args.project_root=args.project_root.resolve();args.initialization=args.initialization.resolve()
    args.output_dir=args.output_dir.resolve();args.output_dir.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads);device=select_device(args.device)
    {'audit':audit,'benchmark':benchmark,'fit':fit}[args.mode](args,device)


if __name__=='__main__':main()
