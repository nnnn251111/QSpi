"""Train/evaluate an apple-only SAM3 text-context adapter from terminal-anchored masks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"outputs/mainline_20261214"
sys.path.insert(0,str(ROOT/"scripts"))
sys.path.insert(0,str(ROOT/"src"))


def records():
    from selector_training import data_splits
    train,dev,test=data_splits()
    rows=[]
    for split,items in (("train",train),("development",dev),("test",test)):
        for row in items:
            image=Path(row["image"])
            archive=image.with_name(image.name.replace("_first.png","_masks.npz"))
            if not archive.is_file():raise FileNotFoundError(archive)
            rows.append(dict(split=split,episode=row["episode"],image=image,archive=archive))
    return rows


def teacher_mask(record):
    with np.load(record["archive"]) as archive:
        indices=archive["frame_indices"].astype(int)
        where=np.flatnonzero(indices==0)
        if len(where)!=1:raise ValueError(f"Episode {record['episode']}: no unique frame-0 mask")
        shape=tuple(int(x) for x in archive["shape"])
        packed=archive["packed"]
        masks=np.unpackbits(packed)[:np.prod(shape)].reshape(shape).astype(bool)
        mask=masks[int(where[0])]
    if not mask.any():raise ValueError(f"Episode {record['episode']}: empty terminal-anchored initial mask")
    return mask


def box_iou_xyxy(a,b):
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    area_a=np.maximum(0,a[2:]-a[:2]).prod();area_b=np.maximum(0,b[2:]-b[:2]).prod()
    return float(inter/max(area_a+area_b-inter,1e-8))


def target_box(mask):
    y,x=np.where(mask)
    if not len(x):raise ValueError("Empty target mask")
    h,w=mask.shape
    return np.array([x.min()/w,y.min()/h,(x.max()+1)/w,(y.max()+1)/h],dtype=np.float32)


def adapt_text(text, context_delta, adapter_down=None, adapter_up=None):
    import torch.nn.functional as F
    value=text+context_delta
    if adapter_down is not None:
        value=value+F.linear(F.gelu(F.linear(value,adapter_down)),adapter_up)
    return value


def make_batch(record,processor,device):
    import torch
    from PIL import Image
    image=Image.open(record["image"]).convert("RGB")
    mask=teacher_mask(record)
    image_inputs=processor(images=image,text="apple",return_tensors="pt")
    label_inputs=processor.image_processor(images=image,segmentation_maps=Image.fromarray(mask.astype(np.uint8)),
        return_tensors="pt")
    if not torch.equal(image_inputs.pixel_values,label_inputs.pixel_values):
        raise AssertionError("Image and mask preprocessing produced different image tensors")
    labels=label_inputs.labels[0].to(device).long()
    if not labels.any():raise ValueError(f"Episode {record['episode']}: transformed teacher mask is empty")
    image_inputs={k:v.to(device) for k,v in image_inputs.items() if torch.is_tensor(v)}
    return image,image_inputs,labels,mask


def predict(model,processor,context_delta,record,device,adapter=None):
    import torch
    import torch.nn.functional as F
    image,inputs,labels,original_mask=make_batch(record,processor,device)
    with torch.no_grad():
        text=model.get_text_features(input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],return_dict=True).pooler_output
    embeddings=text if context_delta is None else adapt_text(text,context_delta,
        adapter[0] if adapter else None,adapter[1] if adapter else None)
    output=model(pixel_values=inputs["pixel_values"],text_embeds=embeddings)
    gt_box=target_box(original_mask)
    boxes=output.pred_boxes[0].detach().float().cpu().numpy()
    query=max(range(len(boxes)),key=lambda i:box_iou_xyxy(boxes[i],gt_box))
    mask_logits=output.pred_masks[0,query].float()
    gt=F.interpolate(labels[None,None].float(),size=mask_logits.shape,mode="nearest")[0,0]
    pred=mask_logits.sigmoid()>.5
    union=(pred|gt.bool()).sum().clamp(min=1)
    iou=float((pred&gt.bool()).sum().float()/union)
    rows=dict(episode=record["episode"],query_box_iou=box_iou_xyxy(boxes[query],gt_box),mask_iou=iou,
        score=float(output.pred_logits[0,query].sigmoid().detach()),presence=float(output.presence_logits[0,0].sigmoid().detach()))
    return rows,mask_logits.detach(),image,original_mask


def render(path,image,mask,teacher,caption):
    from PIL import ImageDraw
    overlay=np.asarray(image).copy()
    overlay[mask]=(.55*overlay[mask]+.45*np.array([255,40,50])).astype(np.uint8)
    overlay[teacher]=(.55*overlay[teacher]+.45*np.array([40,230,255])).astype(np.uint8)
    out=Image.fromarray(overlay);ImageDraw.Draw(out).text((8,8),caption,fill="white",stroke_width=2,stroke_fill="black")
    out.save(path)


def main():
    import torch
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from qspi.sam_loader import load_sam_image
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("train","evaluate"))
    parser.add_argument("--model",type=Path,default=ROOT/"models/SAM3")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--adapter",type=Path)
    parser.add_argument("--epochs",type=int,default=100)
    parser.add_argument("--lr",type=float,default=1e-4)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    rows=records();train=[r for r in rows if r["split"]=="train"]
    development=[r for r in rows if r["split"]=="development"]
    final_test=[r for r in rows if r["split"]=="test"]
    model,processor,_=load_sam_image(args.model,args.device)
    model.eval()
    for param in model.parameters():param.requires_grad_(False)
    sample=make_batch(train[0],processor,args.device)
    with torch.inference_mode():
        base_text=model.get_text_features(input_ids=sample[1]["input_ids"],
            attention_mask=sample[1]["attention_mask"],return_dict=True).pooler_output
    if args.mode=="train":
        args.output.mkdir(parents=True,exist_ok=False)
        checkpoint_dir=args.output/"epoch_checkpoints"
        checkpoint_dir.mkdir()
        delta=torch.nn.Parameter(torch.zeros_like(base_text))
        hidden=base_text.shape[-1];bottleneck=min(64,hidden)
        adapter_down=torch.nn.Parameter(torch.empty(bottleneck,hidden,device=args.device))
        adapter_up=torch.nn.Parameter(torch.zeros(hidden,bottleneck,device=args.device))
        torch.nn.init.kaiming_uniform_(adapter_down,a=5**.5)
        trainable=[delta,adapter_down,adapter_up]
        optimizer=torch.optim.AdamW(trainable,lr=args.lr)
        history=[];best=-1.;best_delta=None
        for epoch in range(args.epochs):
            losses=[]
            for record in train:
                _,inputs,labels,_=make_batch(record,processor,args.device)
                with torch.no_grad():
                    text=model.get_text_features(input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],return_dict=True).pooler_output
                output=model(pixel_values=inputs["pixel_values"],text_embeds=adapt_text(
                    text,delta,adapter_down,adapter_up))
                mask=labels.float();gt=target_box(teacher_mask(record))
                boxes=output.pred_boxes[0].detach().float().cpu().numpy()
                query=max(range(len(boxes)),key=lambda i:box_iou_xyxy(boxes[i],gt))
                logits=output.pred_masks[0,query].float()
                if mask.shape!=logits.shape:mask=F.interpolate(mask[None,None],size=logits.shape,mode="nearest")[0,0]
                bce=F.binary_cross_entropy_with_logits(logits,mask)
                probs=logits.sigmoid();dice=1-(2*(probs*mask).sum()+1)/(probs.sum()+mask.sum()+1)
                classes=F.binary_cross_entropy_with_logits(output.pred_logits[0].float(),
                    F.one_hot(torch.tensor(query,device=args.device),output.pred_logits.shape[1]).float())
                presence=F.binary_cross_entropy_with_logits(output.presence_logits[0,0].float(),
                    torch.ones((),device=args.device))
                loss=bce+2*dice+.2*classes+.2*presence
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(trainable,1.);optimizer.step()
                losses.append(float(loss.detach()))
            with torch.no_grad():
                metrics=[predict(model,processor,delta,r,args.device,(adapter_down,adapter_up))[0] for r in development]
            mean=float(np.mean([m["mask_iou"] for m in metrics]))
            history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),heldout_mean_teacher_iou=mean))
            print(json.dumps(history[-1]),flush=True)
            save_file({k:v.detach().cpu().contiguous() for k,v in {
                "context_delta":delta,"adapter_down":adapter_down,"adapter_up":adapter_up}.items()},
                str(checkpoint_dir/f"epoch_{epoch+1:03d}.safetensors"))
            (args.output/"training_history.json").write_text(json.dumps(history,indent=2)+"\n")
            if mean>best:
                best=mean;best_delta={"context_delta":delta.detach().cpu().clone(),
                    "adapter_down":adapter_down.detach().cpu().clone(),
                    "adapter_up":adapter_up.detach().cpu().clone()}
        if best_delta is None:raise RuntimeError("No adapter checkpoint selected")
        save_file({k:v.contiguous() for k,v in best_delta.items()},str(args.output/"context_delta.safetensors"))
        metadata={"base_config_sha256":hashlib.sha256((args.model/"config.json").read_bytes()).hexdigest(),
            "prompt":"apple","train_examples":len(train),"heldout_examples":len(development),
            "trainable":"apple-only pooled text context plus 64-d residual text adapter; SAM3 shared weights frozen",
            "old_class_regression":"structurally unchanged: adapter is applied only to the apple prompt",
            "pseudo_label_source":"all-terminal-anchored forward SAM3 teacher masks, frame 0",
            "history":history,"best_heldout_mean_teacher_iou":best}
        (args.output/"adapter.json").write_text(json.dumps(metadata,indent=2)+"\n")
        delta=best_delta["context_delta"].to(args.device)
        adapter_down,adapter_up=best_delta["adapter_down"].to(args.device),best_delta["adapter_up"].to(args.device)
    else:
        if not args.adapter:parser.error("evaluate requires --adapter")
        from safetensors.torch import load_file
        metadata=json.loads((args.adapter/"adapter.json").read_text())
        expected=hashlib.sha256((args.model/"config.json").read_bytes()).hexdigest()
        if metadata["base_config_sha256"]!=expected:raise ValueError("Adapter base model mismatch")
        state=load_file(str(args.adapter/"context_delta.safetensors"),device=args.device)
        delta=state["context_delta"]
        adapter_down,adapter_up=state["adapter_down"],state["adapter_up"]
    outdir=args.output if args.mode=="evaluate" else args.output/"qualitative"
    outdir.mkdir(parents=True,exist_ok=True)
    metrics=[];baseline_metrics=[];visualize={99,106,140,172,195}
    for record in development+final_test:
        base_metric,base_logits,image,gt=predict(model,processor,None,record,args.device)
        metric,logits,_,_=predict(model,processor,delta,record,args.device,(adapter_down,adapter_up))
        baseline_metrics.append(base_metric);metrics.append(metric)
        if record["episode"] in visualize:
            for name,pred_logits in (("base",base_logits),("adapter",logits)):
                pred=F.interpolate(pred_logits[None,None],size=gt.shape,mode="bilinear",align_corners=False)[0,0].sigmoid().cpu().numpy()>.5
                render(outdir/f"episode_{record['episode']}_sam3_{name}.png",image,pred,gt,
                    f"episode {record['episode']} | {name} | cyan teacher, red prediction")
    dev_n=len(development)
    report=dict(mode=args.mode,train_examples=len(train),development_examples=dev_n,test_examples=len(final_test),
        baseline_development_mean_teacher_mask_iou=float(np.mean([r["mask_iou"] for r in baseline_metrics[:dev_n]])),
        adapter_development_mean_teacher_mask_iou=float(np.mean([r["mask_iou"] for r in metrics[:dev_n]])),
        baseline_test_mean_teacher_mask_iou=float(np.mean([r["mask_iou"] for r in baseline_metrics[dev_n:]])),
        adapter_test_mean_teacher_mask_iou=float(np.mean([r["mask_iou"] for r in metrics[dev_n:]])),
        baseline_metrics=baseline_metrics,metrics=metrics,
        note="IoU is agreement with terminal-anchored SAM3 pseudo masks, not manually annotated pixel truth.")
    (outdir/"evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="metrics"},indent=2))


if __name__=="__main__":main()
