"""Train/evaluate a causal Qwen candidate-ID selector from terminal-teacher labels."""
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/mainline_20261214"
MODEL = ROOT / "models/Qwen3-VL-4B-Instruct"
TRAIN_ROOTS = [RUN / "terminal_teacher_apple", RUN / "terminal_teacher_reserve_apple"]
HARD_ROOTS = [RUN / "hard_terminal_teacher_apple"]


def records_for(episodes, roots):
    records = []
    for eid in episodes:
        matches = [p for root in roots for p in root.glob(f"shard_*/{eid}_candidates.json")]
        if len(matches) != 1:
            raise ValueError(f"Episode {eid}: expected one teacher record, got {len(matches)}")
        label_path = matches[0]
        label = json.loads(label_path.read_text())
        candidates = [c for c in label["candidates"] if c["score"] >= .5]
        if not candidates or not any(c["id"] == label["target_id"] for c in candidates):
            raise ValueError(f"Episode {eid}: target absent from first-frame candidates")
        if not any(c["id"] == label["destination_id"] for c in candidates):
            raise ValueError(f"Episode {eid}: destination absent from candidates")
        image = label_path.with_name(f"{eid}_first.png")
        if not image.is_file():
            raise FileNotFoundError(image)
        records.append(dict(episode=eid, image=str(image), candidates=candidates,
            target_id=int(label["target_id"]), destination_id=int(label["destination_id"])))
    return records


def data_splits():
    from selector_splits import check_disjoint
    selection = json.loads((RUN / "selection.json").read_text())
    manifest = json.loads((RUN / "selector_evaluation_splits_v3.json").read_text())
    splits = manifest["splits"]
    check_disjoint(selection, splits)
    if splits["train"] != selection["splits"]["train"]:
        raise ValueError("Training selection changed after evaluation splits were frozen")
    from selector_splits import HARD
    expected_development=set(selection["splits"]["validation"] + HARD)
    development_ids=set(splits["development"])
    test_ids=set(splits["test"])
    if (splits["hard_cases"] != HARD or not expected_development.issubset(development_ids) or
            len(splits["train"]) != 70 or len(development_ids)!=15 or len(test_ids)<10 or not (development_ids & test_ids)==set() or
            not test_ids.issubset(selection["splits"]["reserve"])):
        raise ValueError("Invalid expanded development split")
    hard_ids = set(splits["hard_cases"])
    def load(ids):
        return [records_for([eid], HARD_ROOTS if eid in hard_ids else TRAIN_ROOTS)[0] for eid in ids]
    return load(splits["train"]), load(splits["development"]), load(splits["test"])


class SelectorDataset(Dataset):
    def __init__(self, records): self.records = records
    def __len__(self): return len(self.records)
    def __getitem__(self, index):
        r = self.records[index]
        image = np.asarray(Image.open(r["image"]).convert("RGB"))
        candidates = [dict(id=c["id"], prompt=c["prompts"][0], box=c["box"])
                      for c in r["candidates"]]
        return r, image, candidates


def collator(processor, tokenizer):
    from qspi.frontend import load_config, selector_inputs
    task = load_config()["task"]
    def collate(batch):
        rows=[]
        for r,image,candidates in batch:
            images,prompt=selector_inputs(image,task,candidates)
            question=[{"role":"user","content":[{"type":"image"}]*3+[{"type":"text","text":prompt}]}]
            answer=json.dumps({"object_id":r["target_id"],"destination_id":r["destination_id"]},separators=(",",":"))
            full=question+[{"role":"assistant","content":[{"type":"text","text":answer}]}]
            prompt_text=processor.apply_chat_template(question,tokenize=False,add_generation_prompt=True,enable_thinking=False)
            full_text=processor.apply_chat_template(full,tokenize=False,add_generation_prompt=False,enable_thinking=False)
            prefix=processor(text=[prompt_text],images=images,return_tensors="pt")
            encoded=processor(text=[full_text],images=images,return_tensors="pt")
            labels=encoded["input_ids"].clone();labels[:,:prefix["input_ids"].shape[1]]=-100
            rows.append((encoded,labels))
        maxlen=max(x[0]["input_ids"].shape[1] for x in rows)
        ids=torch.full((len(rows),maxlen),tokenizer.pad_token_id,dtype=torch.long)
        attention=torch.zeros((len(rows),maxlen),dtype=torch.long)
        labels=torch.full((len(rows),maxlen),-100,dtype=torch.long)
        for i,(encoded,target) in enumerate(rows):
            n=encoded["input_ids"].shape[1]
            ids[i,:n]=encoded["input_ids"][0];attention[i,:n]=encoded["attention_mask"][0];labels[i,:n]=target[0]
        result={"input_ids":ids,"attention_mask":attention,"labels":labels}
        for key in rows[0][0]:
            if key not in result and key not in ("input_ids","attention_mask"):
                values=[x[0][key] for x in rows]
                result[key]=torch.cat(values,dim=0) if isinstance(values[0],torch.Tensor) else values
        return result
    return collate


def get_model_and_processor(model_path, train=False, adapter=None):
    from transformers import AutoProcessor, AutoModelForImageTextToText
    from peft import LoraConfig, PeftModel, get_peft_model
    processor=AutoProcessor.from_pretrained(model_path,local_files_only=True,
        min_pixels=256*28*28,max_pixels=768*28*28)
    processor.tokenizer.padding_side="right"
    model=AutoModelForImageTextToText.from_pretrained(model_path,local_files_only=True,
        dtype=torch.bfloat16,attn_implementation="sdpa")
    if train:
        for name,param in model.named_parameters():
            if "visual" in name: param.requires_grad=False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
        model.enable_input_require_grads()
        # BF16 LoRA does not use bitsandbytes; importing it can trigger Triton C compilation.
        from peft.tuners.lora import model as lora_model
        lora_model.is_bnb_available = lambda: False
        lora_model.is_bnb_4bit_available = lambda: False
    if adapter:
        model=PeftModel.from_pretrained(model,adapter,is_trainable=train)
    elif train:
        model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,bias="none",
            target_modules=r"^model\.language_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$"))
    return model,processor


def output_ids(text):
    match = re.search(r"\{.*?\}",text,re.S)
    if not match: return None
    try:
        value=json.loads(match.group())
        return int(value["object_id"]),int(value["destination_id"])
    except (ValueError,TypeError,KeyError): return None


@torch.inference_mode()
def evaluate(model,processor,records,device,max_new_tokens=32):
    from qspi.frontend import load_config,selector_inputs
    model.eval(); rows=[]
    for r in records:
        image=np.asarray(Image.open(r["image"]).convert("RGB"))
        candidates=[dict(id=c["id"],prompt=c["prompts"][0],box=c["box"]) for c in r["candidates"]]
        images,prompt=selector_inputs(image,load_config()["task"],candidates)
        text=processor.apply_chat_template([{"role":"user","content":[{"type":"image"}]*3+
            [{"type":"text","text":prompt}]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=processor(text=[text],images=images,return_tensors="pt").to(device)
        out=model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False)
        answer=processor.batch_decode(out[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
        pred=output_ids(answer)
        rows.append(dict(episode=r["episode"],target_correct=bool(pred and pred[0]==r["target_id"]),
            destination_correct=bool(pred and pred[1]==r["destination_id"]),answer=answer))
    return rows


def development_metrics(rows, loss):
    from selector_splits import HARD
    joint=sum(r["target_correct"] and r["destination_correct"] for r in rows)
    hard=[r for r in rows if r["episode"] in HARD]
    hard_joint=sum(r["target_correct"] and r["destination_correct"] for r in hard)
    if not rows or len(hard)!=len(HARD):
        raise ValueError("Development metrics require all hard episodes")
    return {"joint_accuracy":joint/len(rows),"hard_joint_accuracy":hard_joint/len(hard),
            "selection_score":hard_joint*(len(rows)+1)+joint+0.1/(1+loss)}


def loss_stalled(history, patience, min_delta=1e-4):
    import math
    best=float("inf");stale=0
    for row in history:
        if "eval_loss" not in row:
            continue
        loss=float(row["eval_loss"])
        if not math.isfinite(loss):
            raise ValueError("Non-finite validation loss; inspect the run before resuming")
        if loss < best-min_delta:
            best=loss;stale=0
        else:
            stale+=1
    return stale>=patience


def evaluation_report(model, processor, development, test, device):
    from selector_splits import HARD
    dev=evaluate(model,processor,development,device)
    reserve=evaluate(model,processor,test,device)
    report={"development_validation":dev,
            "hard_cases":[r for r in dev if r["episode"] in HARD],"reserve_test":reserve}
    summary={}
    for name,rows in report.items():
        failed=[r["episode"] for r in rows if not (r["target_correct"] and r["destination_correct"])]
        summary[name]={"total":len(rows),"joint_correct":len(rows)-len(failed),"failed_episodes":failed}
    all_rows=dev+reserve
    summary["acceptance"]={"total":len(all_rows),"passed":bool(all_rows) and all(
        r["target_correct"] and r["destination_correct"] for r in all_rows),
        "scope":"final selector test: target and destination IDs; excludes robot execution and mask quality"}
    report["summary"]=summary
    return report


def benchmark(args):
    from torch.utils.data import DataLoader,Subset
    model,processor=get_model_and_processor(args.model,train=True)
    model.to("cuda:0").train()
    train,_,_=data_splits();dataset=SelectorDataset(train);collate=collator(processor,processor.tokenizer)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.learning_rate)
    results=[]
    for batch_size in (1,2,4,8,16):
        for workers in (0,2,4,8):
            torch.cuda.reset_peak_memory_stats()
            loader=DataLoader(dataset,batch_size=batch_size,shuffle=False,num_workers=workers,
                pin_memory=True,collate_fn=collate,persistent_workers=workers>0)
            try:
                times=[]
                for step,batch in enumerate(loader):
                    batch={k:v.to("cuda:0") if isinstance(v,torch.Tensor) else v for k,v in batch.items()}
                    torch.cuda.synchronize();started=time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    loss=model(**batch).loss
                    loss.backward();optimizer.step();torch.cuda.synchronize()
                    if step>0:times.append(time.perf_counter()-started)
                    if step>=2:break
                if not times:raise RuntimeError("Insufficient benchmark batches")
                result=dict(batch_size=batch_size,workers=workers,examples_per_second=batch_size/float(np.median(times)),
                    peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,seconds_per_step=float(np.median(times)))
                results.append(result);print(json.dumps(result),flush=True)
            except torch.cuda.OutOfMemoryError:
                optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache()
                print(json.dumps(dict(batch_size=batch_size,workers=workers,oom=True)),flush=True)
            finally:
                if workers:
                    del loader
                torch.cuda.reset_peak_memory_stats()
    if not results:raise RuntimeError("Every selector training batch size OOMed")
    best=max(results,key=lambda x:x["examples_per_second"])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(results=results,recommended=best,gpu=torch.cuda.get_device_name(0)),indent=2)+"\n")
    print("RECOMMENDED",json.dumps(best),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("audit","benchmark","train","evaluate"))
    p.add_argument("--model",type=Path,default=MODEL);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--adapter",type=Path);p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--workers",type=int,default=4);p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--gradient-accumulation-steps",type=int,default=1)
    p.add_argument("--early-stopping-patience",type=int,default=10)
    p.add_argument("--resume-from-checkpoint",type=Path)
    p.add_argument("--learning-rate",type=float,default=5e-5)
    args=p.parse_args()
    if args.mode=="audit":
        from qspi.frontend import load_config
        try:
            train,validation,test=data_splits()
            expected=load_config()["sam_prompts"][0]
            mismatches=[r["episode"] for r in train+validation+test
                if not any(expected in c["prompts"] for c in r["candidates"])]
            report={"train":len(train),"development_validation":len(validation),
                "hard_cases":sum(r["episode"] in (126,140,157,163,166) for r in validation),
                "test":len(test),"independent_test":len(test),"acceptance_total":len(validation)+len(test),
                "deployment_prompt":expected,"records_missing_deployment_prompt":mismatches,
                "record_errors":[],"training_ready":not mismatches,
                "teacher":"terminal identity; video mask quality is not certified by this audit"}
        except (ValueError, FileNotFoundError, KeyError) as exc:
            report={"training_ready":False,"record_errors":[str(exc)]}
        print(json.dumps(report,indent=2))
        return
    train,validation,test=data_splits()
    if args.mode=="benchmark":benchmark(args);return
    if not args.model.is_dir(): raise FileNotFoundError(args.model)
    model,processor=get_model_and_processor(args.model,train=args.mode=="train",adapter=args.adapter)
    model.to(torch.device("cuda",int(os.environ.get("LOCAL_RANK",0))))
    if args.mode=="evaluate":
        device=next(model.parameters()).device
        report=evaluation_report(model,processor,validation,test,device)
        args.output.mkdir(parents=True,exist_ok=True)
        (args.output/"evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report["summary"],indent=2))
        return
    from qspi.frontend import load_config
    expected=load_config()["sam_prompts"][0]
    mismatches=[r["episode"] for r in train if not any(expected in c["prompts"] for c in r["candidates"])]
    if mismatches:
        raise ValueError(f"Training labels use candidates from a different SAM prompt than deployment ({expected!r}); regenerate selector labels first. Mismatched episodes: {mismatches}")
    from transformers import Trainer,TrainingArguments
    training=TrainingArguments(output_dir=str(args.output),num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,warmup_ratio=.05,weight_decay=.01,bf16=True,
        gradient_checkpointing=True,dataloader_num_workers=args.workers,dataloader_pin_memory=True,
        logging_steps=1,save_strategy="epoch",eval_strategy="epoch",report_to=["wandb"],
        run_name=args.output.name,remove_unused_columns=False,ddp_find_unused_parameters=False,
        save_total_limit=3,load_best_model_at_end=True,metric_for_best_model="eval_selection_score",greater_is_better=True)
    from transformers import TrainerCallback
    class SaveAdapter(TrainerCallback):
        def on_save(self,args,state,control,**kwargs):
            if not state.is_world_process_zero:
                return control
            model_to_save=kwargs["model"].module if hasattr(kwargs["model"],"module") else kwargs["model"]
            adapter_dir=Path(args.output_dir)/"adapter-latest"
            model_to_save.save_pretrained(adapter_dir)
            processor.save_pretrained(adapter_dir)
            return control
    class StopOnValidationLoss(TrainerCallback):
        def on_evaluate(self,args,state,control,metrics=None,**kwargs):
            # Trainer logs evaluation before this callback; history survives checkpoint resume.
            if loss_stalled(state.log_history, patience=args_early_stopping_patience):
                control.should_training_stop=True
            return control
    args_early_stopping_patience=args.early_stopping_patience
    class SelectorTrainer(Trainer):
        def evaluation_loop(self, *loop_args, **loop_kwargs):
            output=super().evaluation_loop(*loop_args, **loop_kwargs)
            # Every rank generates its shard without DDP forward collectives.
            rank=self.args.process_index;world=self.args.world_size
            unwrapped=self.accelerator.unwrap_model(self.model)
            rows=evaluate(unwrapped,processor,validation[rank::world],self.args.device)
            if world>1:
                gathered=[None]*world
                torch.distributed.all_gather_object(gathered,rows)
                rows=[r for shard in gathered for r in shard]
            metrics=development_metrics(rows,output.metrics["eval_loss"])
            output.metrics.update({"eval_"+k:v for k,v in metrics.items()})
            if self.is_world_process_zero():
                Path(self.args.output_dir).mkdir(parents=True,exist_ok=True)
                (Path(self.args.output_dir)/f"development-step-{self.state.global_step}.json").write_text(
                    json.dumps({"metrics":metrics,"rows":rows},indent=2)+"\n")
            return output
    trainer=SelectorTrainer(model=model,args=training,train_dataset=SelectorDataset(train),
        eval_dataset=SelectorDataset(validation),data_collator=collator(processor,processor.tokenizer),
        callbacks=[SaveAdapter(),StopOnValidationLoss()])
    trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    if trainer.is_world_process_zero():
        trainer.save_model(args.output/"adapter-best");processor.save_pretrained(args.output/"adapter-best")
        del trainer,model;torch.cuda.empty_cache()
        model,processor=get_model_and_processor(args.model,adapter=args.output/"adapter-best")
        model.to("cuda:0")
        report=evaluation_report(model,processor,validation,test,"cuda:0")
        (args.output/"evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps(report["summary"],indent=2))


if __name__=="__main__":main()
