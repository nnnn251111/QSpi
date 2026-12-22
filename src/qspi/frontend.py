"""One causal Qwen/SAM3 frontend for offline data and live observations."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=ROOT / "configs/mainline.json"):
    config = json.loads(Path(path).read_text())
    if config["action_dim"] != 8 or config["observation_stride"] < 1:
        raise ValueError("Invalid single-arm contract")
    return config


def fingerprint(config):
    # Optimizer settings do not change the image contract or the generated dataset.
    contract = {key: value for key, value in config.items() if key != "training"}
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def paint(rgb, object_mask, destination_mask, scale=.1):
    rgb = np.asarray(rgb)
    masks = [np.asarray(m) for m in (object_mask, destination_mask)]
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("Expected uint8 HWC RGB")
    if any(m.dtype != bool or m.shape != rgb.shape[:2] for m in masks):
        raise ValueError("Masks must be bool and match image resolution")
    if not np.isfinite(scale) or not 0 <= scale <= 1:
        raise ValueError("Invalid background scale")
    output = np.floor(rgb.astype(np.float32) * scale).astype(np.uint8)
    keep = masks[0] | masks[1]
    output[keep] = rgb[keep]
    return output


def _appearance(rgb, box):
    x0,y0,x1,y1=np.asarray(box,dtype=int)
    crop=rgb[max(0,y0):min(rgb.shape[0],y1),max(0,x0):min(rgb.shape[1],x1)]
    if not crop.size:return None
    hist=np.concatenate([np.histogram(crop[...,i],bins=8,range=(0,256))[0] for i in range(3)]).astype(float)
    return hist/(np.linalg.norm(hist)+1e-8)


def rank_reacquisition(rgb, candidates, history, frame_index):
    """Return a unique motion/appearance match, or None when evidence is ambiguous."""
    if not candidates or not history:return None
    previous=history[-1]
    predicted=np.asarray(previous['box'],dtype=float)
    if len(history)>1:
        older=history[-2]
        span=previous['frame']-older['frame']
        if span>0:
            predicted+= (np.asarray(previous['box'])-np.asarray(older['box'])) * ((frame_index-previous['frame'])/span)
    h,w=rgb.shape[:2];diagonal=float(np.hypot(w,h));prior=previous.get('appearance')
    ranked=[]
    for candidate in candidates:
        box=np.asarray(candidate['box'],dtype=float)
        center_distance=np.linalg.norm((box[:2]+box[2:]-predicted[:2]-predicted[2:])*.5)/diagonal
        area_ratio=np.prod(box[2:]-box[:2])/max(np.prod(predicted[2:]-predicted[:2]),1.)
        area_penalty=min(abs(np.log(max(area_ratio,1e-6))),2.)*.015
        current=_appearance(rgb,box)
        similarity=float(np.dot(prior,current)) if prior is not None and current is not None else 0.
        score=center_distance+area_penalty+.08*(1.-similarity)
        ranked.append((score,candidate))
    ranked.sort(key=lambda row:row[0])
    if ranked[0][0]>.35 or (len(ranked)>1 and ranked[1][0]-ranked[0][0]<.05):
        return None
    return ranked[0][1],float(ranked[0][0])


def load_qwen(model_path, device, adapter_path=None):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True,
        min_pixels=256*28*28, max_pixels=768*28*28)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_path,
        local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa")
    if adapter_path:
        # BF16 LoRA does not use bitsandbytes; PEFT's optional probe imports Triton and may need a C compiler.
        from peft.tuners.lora import model as lora_model
        lora_model.is_bnb_available = lambda: False
        lora_model.is_bnb_4bit_available = lambda: False
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    model = model.to(device).eval()
    return model, processor


def selector_inputs(image, task, candidates):
    """The same current-frame inputs for selector experiments, supervision and deployment."""
    from PIL import ImageDraw
    if not candidates or len(candidates) > 8:
        raise ValueError("Expected 1..8 SAM candidates")
    h, w = image.shape[:2]
    canvas = Image.new("RGB", (240 * len(candidates), 300), "white")
    draw = ImageDraw.Draw(canvas)
    table = []
    ids = set()
    for i, c in enumerate(candidates):
        if type(c['id']) is not int or c['id'] in ids:
            raise ValueError("Candidate IDs must be unique integers")
        ids.add(c['id'])
        box = np.asarray(c['box'], dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("Invalid candidate box")
        x0,y0,x1,y1 = box
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("Candidate box outside frame")
        crop = Image.fromarray(image).crop((max(0,int(x0)-4), max(0,int(y0)-4),
            min(w,int(x1)+5), min(h,int(y1)+5)))
        # Keep equal magnification; a large plate may extend beyond its cell.
        crop = crop.resize((crop.width*2,crop.height*2))
        cell = Image.new("RGB", (240,245), "white")
        cell.paste(crop, ((240-crop.width)//2,0))
        canvas.paste(cell, (i*240,55))
        draw.text((i*240+10,20),f"ID {c['id']} ({x1-x0:g}x{y1-y0:g} px)",fill="black")
        table.append(dict(id=c['id'],prompt=c['prompt'],box=c['box'],box_area=float((x1-x0)*(y1-y0))))
    prompt = (f"Task: {task}. Image 1 is the full scene. Image 2 shows SAM candidates with IDs; "
        "all crops use the SAME magnification. Image 3 is a real reference of the correct small round red apple. "
        "Compare candidates jointly, preserving their relative size and scene context. The target is the SMALL "
        "ROUND RED APPLE, not the peach, tomato with green calyx, or large elongated dark red apple. "
        "Use size as supporting evidence, not the only evidence. The destination must be a black plate candidate. "
        "Candidate IDs, SAM prompts and ORIGINAL pixel geometry: " + json.dumps(table) +
        '. Return only JSON {"object_id": integer, "destination_id": integer}. Use -1 if unsure. Do not output boxes.')
    reference = Image.open(ROOT/'configs/reference_object.png').convert('RGB')
    return [Image.fromarray(image), canvas, reference], prompt


def candidate_plan(answer, candidates, width, height):
    from qspi.contract import parse_json, validate_plan
    selected = parse_json(answer)
    if not isinstance(selected, dict):
        raise ValueError("Selector must return an object")
    object_prompt, destination_prompt = load_config()["sam_prompts"]
    plan = dict(supported=True, object="red apple", destination="black plate")
    for field, role, box_key in (("object_id",object_prompt,"object_box"),
                                ("destination_id","black plate","destination_box")):
        oid = selected.get(field)
        matches = [c for c in candidates if c['id'] == oid and c['prompt'] == role]
        if type(oid) is not int or oid < 0 or len(matches) != 1:
            raise ValueError(f"Invalid or ambiguous {field}: {oid}")
        plan[box_key] = (np.asarray(matches[0]['box']) * ([1000/width,1000/height]*2)).tolist()
    return validate_plan(plan)


def qwen_plan(image, model_path, device, task, candidates, loaded=None, adapter_path=None, selector_data=None):
    import torch
    model, processor = loaded if loaded is not None else load_qwen(model_path, device, adapter_path)
    try:
        images, prompt = selector_data if selector_data is not None else selector_inputs(image, task, candidates)
        text = processor.apply_chat_template([{"role":"user","content":[{"type":"image"}]*3+
            [{"type":"text","text":prompt}]}],tokenize=False,add_generation_prompt=True,
            enable_thinking=False)
        inputs = processor(text=[text],images=images,return_tensors="pt").to(device)
        with torch.inference_mode():
            output = model.generate(**inputs,max_new_tokens=96,do_sample=False)
        answer = processor.batch_decode(output[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)[0]
        h,w = image.shape[:2]
        return candidate_plan(answer,candidates,w,h), answer
    finally:
        if loaded is None:
            del model
            import gc
            gc.collect()
            torch.cuda.empty_cache()


class Frontend:
    def __init__(self, config, models, device="cuda:0"):
        self.config, self.models, self.device = config, Path(models), device
        self.model = self.processor = self.session = None
        self.next_index = 0
        self.plan = None
        self.session_offset = 0

    def _new_video_session(self):
        import torch
        session=self.processor.init_video_session(inference_device=self.device,
            video_storage_device="cpu",dtype=torch.float32)
        self.processor.add_text_prompt(session,self.config["sam_prompts"])
        # Transformers 5.0 video code expects tensors, while get_text_features returns ModelOutput.
        with torch.inference_mode():
            for pid in session.prompts:
                features=self.model.detector_model.get_text_features(
                    input_ids=session.prompt_input_ids[pid],
                    attention_mask=session.prompt_attention_masks[pid])
                embedding=features.pooler_output
                if (getattr(self.model,"_qspi_context_prompt",None)==self.config["sam_prompts"][0]
                        and self.config.get("sam3_adapter")):
                    embedding=embedding+self.model._qspi_context_delta.to(embedding)
                    if self.model._qspi_adapter_down is not None:
                        embedding=embedding+torch.nn.functional.linear(
                            torch.nn.functional.gelu(torch.nn.functional.linear(
                                embedding,self.model._qspi_adapter_down.to(embedding))),
                            self.model._qspi_adapter_up.to(embedding))
                session.prompt_embeddings[pid]=embedding
        return session

    def reset(self, image, plan=None, raw_answer=None, qwen_loaded=None, observe=None):
        import torch
        self.session = None
        if self.model is None:
            from qspi.sam_loader import load_sam_video
            adapter=ROOT/self.config["sam3_adapter"] if self.config.get("sam3_adapter") else None
            self.model, self.processor, self.loading = load_sam_video(
                self.models / "SAM3", self.device, adapter)
        self.model.config.hotstart_delay = self.config["sam_hotstart_delay"]
        self.session = self._new_video_session()
        self.ids, self.missing, self.next_index = {}, {"object":0,"destination":0}, 0
        self.session_offset=0
        self.track_history={"object":[],"destination":[]}
        self.initial_result = self.segment(image, 0)
        if plan is None:
            result=self.initial_result
            candidates=[]
            for i,oid in enumerate(result['object_ids'].tolist()):
                prompt=next((p for p,ids in result['prompt_to_obj_ids'].items() if oid in ids),None)
                if prompt in self.config['sam_prompts'] and float(result['scores'][i])>=.5:
                    candidates.append(dict(id=oid,prompt=prompt,box=result['boxes'][i].cpu().tolist()))
            if not all(any(c['prompt']==p for c in candidates) for p in self.config['sam_prompts']):
                raise ValueError('SAM first frame is missing required target candidates')
            selector_data = selector_inputs(image, self.config['task'], candidates)
            if observe is not None:
                observe('candidates', dict(candidates=candidates, selector_prompt=selector_data[1],
                    qwen_model=self.config['qwen_model']),
                    dict(selector_montage=np.asarray(selector_data[0][1]),
                         selector_reference=np.asarray(selector_data[0][2])))
            selection_started = time.monotonic()
            adapter=ROOT/self.config['qwen_adapter'] if self.config.get('qwen_adapter') else None
            # Qwen runs only at initialization; share a 24 GiB GPU with pi0.5 by parking SAM weights on CPU.
            offload = qwen_loaded is None and str(self.device).startswith('cuda')
            if offload:
                self.model.to('cpu')
                torch.cuda.empty_cache()
            try:
                self.plan,self.raw_answer=qwen_plan(image,self.models/self.config['qwen_model'],
                    self.device,self.config['task'],candidates,qwen_loaded,adapter,selector_data)
            finally:
                if offload:
                    self.model.to(self.device)
            if observe is not None:
                observe('selected', dict(candidates=candidates, raw_answer=self.raw_answer,
                    plan=self.plan, qwen_model=self.config['qwen_model'],
                    selection_elapsed_s=time.monotonic()-selection_started), {})
        else:
            from qspi.contract import validate_plan
            self.plan,self.raw_answer=validate_plan(plan),raw_answer

    def segment(self, image, index):
        import torch
        data=self.processor(images=Image.fromarray(image),return_tensors='pt').to(self.device)
        with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16):
            output=self.model(inference_session=self.session,frame=data.pixel_values,frame_idx=index)
        return self.processor.postprocess_outputs(self.session,output,original_sizes=data.original_sizes)

    def process(self, image, index):
        from qspi.contract import select_mask
        if self.session is None or index != self.next_index:
            raise ValueError(f"Reset required or out-of-order frame: expected {self.next_index}, got {index}")
        started=time.perf_counter()
        if index-self.session_offset==0:
            result,self.initial_result=self.initial_result,None
        else:
            result=self.segment(image,index-self.session_offset)
        ids = result["object_ids"].tolist()
        masks = result["masks"].cpu().numpy().astype(bool)
        boxes, scores = result["boxes"].cpu().numpy(), result["scores"].cpu().numpy()
        prompts=result["prompt_to_obj_ids"]
        recovery={}
        missing_labels=[label for label in ("object","destination") if self.ids.get(label) not in ids]
        if missing_labels and index>0:
            self.session=self._new_video_session()
            self.session_offset=index
            result=self.segment(image,0)
            ids=result["object_ids"].tolist()
            masks=result["masks"].cpu().numpy().astype(bool)
            boxes,scores=result["boxes"].cpu().numpy(),result["scores"].cpu().numpy()
            prompts=result["prompt_to_obj_ids"]
            for label,prompt in zip(("object","destination"),self.config["sam_prompts"],strict=True):
                indices=[i for i,oid in enumerate(ids) if oid in prompts.get(prompt,[]) and scores[i]>=.5]
                options=[dict(id=ids[i],prompt=prompt,box=boxes[i].tolist()) for i in indices]
                match=rank_reacquisition(image,options,self.track_history[label],index)
                if match is None:
                    self.session=None
                    raise ValueError(f"Lost {label} identity; single-frame reacquisition was ambiguous")
                candidate,match_score=match
                self.ids[label]=candidate["id"]
                recovery[label]=dict(reacquired=True,match_score=match_score)
        selected, status = {}, {}
        for label, prompt, key in zip(("object","destination"), self.config["sam_prompts"],
                ("object_box","destination_box"), strict=True):
            if index == 0:
                candidates = [i for i, oid in enumerate(ids) if oid in prompts.get(prompt, [])]
                h,w = image.shape[:2]
                target = np.asarray(self.plan[key]) * [w,h,w,h] / 1000
                best = select_mask(boxes[candidates], scores[candidates], masks[candidates], target)
                self.ids[label] = ids[candidates[best]]
            oid = self.ids[label]
            if oid in ids:
                selected[label] = masks[ids.index(oid)]
                if not selected[label].any():
                    self.session = None
                    raise ValueError(f'Empty {label} mask; task reset required')
                self.missing[label] = 0
                status[label] = dict(id=oid, visible=True, score=float(scores[ids.index(oid)]))
                self.track_history[label].append(dict(frame=index,box=boxes[ids.index(oid)].tolist(),
                    appearance=_appearance(image,boxes[ids.index(oid)])))
                self.track_history[label]=self.track_history[label][-2:]
                if label in recovery:status[label].update(recovery[label])
            else:
                selected[label] = np.zeros(image.shape[:2], dtype=bool)
                self.missing[label] += 1
                status[label] = dict(id=oid, visible=False, missing_updates=self.missing[label])
                if self.missing[label] > self.config["max_missing_updates"]:
                    self.session = None
                    raise ValueError(f"Lost {label} identity; task reset required")
        enhanced = paint(image, selected["object"], selected["destination"], self.config["background_scale"])
        self.next_index += 1
        # SAM3 streaming state needs the frame cache; reset releases it at episode boundaries.
        return enhanced, selected, dict(frame_index=index, plan=self.plan, raw_answer=self.raw_answer,
            objects=status, elapsed_s=time.perf_counter()-started, unix_time=time.time(),
            contract_sha256=fingerprint(self.config), status="tracking")


def publish(root, rgb, enhanced, masks, metadata):
    root.mkdir(parents=True, exist_ok=True)
    overlay = rgb.copy()
    for label, color in (("object",[255,50,80]),("destination",[40,200,255])):
        mask = masks[label]
        overlay[mask] = (overlay[mask]*.55 + np.array(color)*.45).astype(np.uint8)
        im = Image.fromarray(mask.astype(np.uint8)*255)
        im.save(root / f"{label}.tmp.png")
        (root/f"{label}.tmp.png").replace(root/f"{label}.png")
    for name, pixels in (("raw",rgb),("policy",enhanced),("overlay",overlay)):
        Image.fromarray(pixels).save(root/f"{name}.tmp.png")
        (root/f"{name}.tmp.png").replace(root/f"{name}.png")
    (root/'status.tmp.json').write_text(json.dumps(metadata, ensure_ascii=False))
    (root/'status.tmp.json').replace(root/'status.json')


def serve(args):
    from qspi.recording import InferenceRecorder, run_id
    config = load_config(args.config)
    frontend = Frontend(config, args.models, args.device)
    lock = threading.Lock()
    recordings = {}
    standalone = f'standalone_{time.time_ns()}'
    def recorder(name):
        name = run_id(name)
        if name not in recordings:
            folder = args.output/'recordings'/name
            folder.mkdir(parents=True, exist_ok=False)
            recordings[name] = InferenceRecorder(folder, args.output if args.ui else None)
        return recordings[name]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            name = self.path.split("?",1)[0].lstrip("/")
            if name == "contract":
                body, kind = json.dumps(dict(config=config,sha256=fingerprint(config))).encode(), "application/json"
            elif name == "":
                if not args.ui:
                    self.send_error(404, 'UI disabled; use recorded deployment video'); return
                body, kind = (ROOT/'src/qspi/mainline.html').read_bytes(), "text/html; charset=utf-8"
            elif name in ("raw.png","policy.png","overlay.png","object.png","destination.png","status.json"):
                if not args.ui:
                    self.send_error(404, 'UI disabled'); return
                path = args.output/name
                if not path.exists():
                    self.send_error(404); return
                body, kind = path.read_bytes(), "application/json" if name.endswith('.json') else "image/png"
            else:
                self.send_error(404); return
            self.send_response(200); self.send_header("Content-Type",kind)
            self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(body)

        def do_POST(self):
            capture = {}
            rgb = None
            active_recorder = None
            try:
                if self.path not in ("/reset","/process","/finish"):
                    self.send_error(404); return
                length = int(self.headers.get("Content-Length",0))
                if not 0 < length < 4*1024*1024:
                    raise ValueError("Invalid image payload size")
                if self.path == '/finish':
                    name = run_id(json.loads(self.rfile.read(length))['run_id'])
                    with lock:
                        if name in recordings:
                            recordings[name].close()
                    self.send_response(204); self.end_headers(); return
                with np.load(io.BytesIO(self.rfile.read(length)), allow_pickle=False) as data:
                    rgb, index = data["head"], int(data["index"])
                    capture = json.loads(str(data['context'])) if 'context' in data else {}
                if not isinstance(capture, dict):
                    raise ValueError('Invalid capture metadata')
                for key in ('observation_monotonic','head_timestamp','wrist_timestamp'):
                    if key in capture and (type(capture[key]) not in (int,float) or not np.isfinite(capture[key])):
                        raise ValueError('Invalid capture timestamp')
                if rgb.shape != (480,640,3) or rgb.dtype != np.uint8:
                    raise ValueError("Expected 640x480 uint8 RGB")
                with lock:
                    active_recorder = recorder(capture.get('run_id', standalone))
                    base = dict(capture=capture, frame_index=index, request_monotonic=time.monotonic(),
                                task=config['task'], contract_sha256=fingerprint(config))
                    if self.path == "/reset":
                        active_recorder.submit(rgb,None,{},dict(base,status='initializing',unix_time=time.time()))
                        def observe(stage, details, arrays):
                            active_recorder.submit(rgb,None,arrays,dict(base, **details, status=stage,
                                completed_monotonic=time.monotonic(),unix_time=time.time()))
                        frontend.reset(rgb, observe=observe)
                    enhanced,masks,meta = frontend.process(rgb,index)
                    meta.update(base, completed_monotonic=time.monotonic())
                    active_recorder.submit(rgb,enhanced,masks,meta)
                buf=io.BytesIO(); np.save(buf,enhanced,allow_pickle=False)
                self.send_response(200); self.send_header("Content-Type","application/octet-stream")
                self.send_header("X-QSpi-Contract",fingerprint(config)); self.end_headers(); self.wfile.write(buf.getvalue())
            except Exception as exc:
                frontend.session = None
                if active_recorder is not None and rgb is not None:
                    active_recorder.submit(rgb,None,{},dict(capture=capture,status='error',error=str(exc),
                        completed_monotonic=time.monotonic(),unix_time=time.time()))
                self.send_error(422, str(exc))
    print(f"Frontend http://127.0.0.1:{args.port}; UI={args.ui}; asynchronous recording enabled", flush=True)
    server = ThreadingHTTPServer(("127.0.0.1",args.port),Handler)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        for item in recordings.values():
            item.close()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=ROOT/'configs/mainline.json')
    p.add_argument("--models",type=Path,default=ROOT/'models')
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--output",type=Path,default=ROOT/'outputs/live_mainline')
    p.add_argument("--port",type=int,default=8780)
    p.add_argument("--ui",action='store_true',help='Optional historical inference snapshots; disabled by default')
    serve(p.parse_args())


if __name__ == "__main__":
    main()
