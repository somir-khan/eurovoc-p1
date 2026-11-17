"""Download only pinned weights/tokenizers before offline compute jobs."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME',str(ROOT/'models'))
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
from huggingface_hub import snapshot_download
from p1lib import read,save,sha
def main():
    manifest=[]
    for key,spec in read(ROOT/'models.lock.json').items():
        path=Path(snapshot_download(spec['repo'],revision=spec['revision'],allow_patterns=['*.json','*.txt','*.model','model.safetensors','*.safetensors.index.json','model-*.safetensors','1_Pooling/*']))
        weights=list(path.glob('*.safetensors'));assert weights, 'Missing safe weights for '+key
        manifest.append({'model':key,'repo':spec['repo'],'revision':spec['revision'],
                         'files':{str(p.relative_to(path)):sha(p) for p in path.rglob('*') if p.is_file()}})
        print('Downloaded',key,spec['revision'],flush=True)
    save(ROOT/'models/download_manifest.json',manifest)
if __name__=='__main__':main()
