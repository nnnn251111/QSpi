"""Download public mirror weights; require pinned official sizes and SHA256 before use."""
import argparse,concurrent.futures,hashlib,json,os,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'outputs/mainline_20261214/model_research/model_download_manifest.json'


def content_range_ok(header,start,end,total):
    return header==f'bytes {start}-{end}/{total}'


def download(model,row):
    name=row['file'];assert '/' not in name
    out=ROOT/'models'/model/name;out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists() and out.stat().st_size==row['size']:
        if not row['sha256'] or hashlib.file_digest(out.open('rb'),'sha256').hexdigest()==row['sha256']:return
    url=f'https://modelscope.cn/models/Qwen/{model}/resolve/master/{name}'
    temp=out.with_suffix(out.suffix+'.mirror-part')
    if row['sha256']:
        total=row['size'];chunk=32*1024*1024
        progress=temp.with_suffix(temp.suffix+'.json')
        done=set(json.loads(progress.read_text())) if progress.exists() else set()
        fd=os.open(temp,os.O_RDWR|os.O_CREAT,0o644)
        if os.fstat(fd).st_size != total:os.ftruncate(fd,total)
        import threading
        lock=threading.Lock()
        def piece(start):
            if start in done:return
            end=min(start+chunk,total)-1
            for attempt in range(6):
                try:
                    req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}'})
                    with urllib.request.urlopen(req,timeout=180) as response:
                        if not content_range_ok(response.headers.get('Content-Range'),start,end,total):raise ValueError('Mirror returned wrong range')
                        pos=start
                        while pos<=end:
                            data=response.read(min(1024*1024,end+1-pos))
                            if not data:raise ValueError('Truncated response')
                            written=os.pwrite(fd,data,pos)
                            if written!=len(data):raise OSError('Short file write')
                            pos+=written
                    with lock:
                        done.add(start)
                        with progress.open('w') as stream:json.dump(sorted(done),stream)
                    return
                except Exception as exc:
                    if attempt==5:raise
                    print("RETRY",model,name,start,attempt,type(exc).__name__,flush=True)
                    time.sleep(min(60,2**attempt))
            raise AssertionError('unreachable')
        try:
            with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(piece,range(0,total,chunk)))
        finally:os.close(fd)
        with temp.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
        if actual!=row['sha256']:raise ValueError('Mirror weight SHA256 differs from pinned official model')
    else:
        # Small config files use the fixed official revision, so mirror changes cannot alter the processor.
        revision=json.loads(MANIFEST.read_text())[model]['revision']
        url=f'https://huggingface.co/Qwen/{model}/resolve/{revision}/{name}'
        with urllib.request.urlopen(url,timeout=30) as response:raw=response.read()
        if len(raw)!=row['size']:raise ValueError('Wrong config size')
        temp.write_bytes(raw)
    temp.replace(out)
    print('FILE',model,name,row['size'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model');args=p.parse_args();manifest=json.loads(MANIFEST.read_text());data=manifest[args.model]
    for row in sorted(data['files'],key=lambda x:x['size']):download(args.model,row)
    weights=[x['file'] for x in data['files'] if x['sha256']]
    marker=ROOT/'models'/args.model/'download_complete.json'
    marker.write_text(json.dumps(dict(repo='Qwen/'+args.model,revision=data['revision'],weight_shards=weights,mirror_weights_sha256_verified=True,completed_unix=time.time()),indent=2)+'\n')
    print('COMPLETE',args.model,flush=True)
