"""Download/check the official CIFAR-100-C archive; safely extract only required arrays."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import tarfile
import time
import requests

CORRUPTIONS=('gaussian_noise','shot_noise','impulse_noise','defocus_blur','glass_blur','motion_blur','zoom_blur','snow','frost','fog','brightness','contrast','elastic_transform','pixelate','jpeg_compression')
URL='https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1'
MD5='11f0ed0f1191edbf9fa23466ae6021d3'


def checksum(path):
    h=hashlib.md5()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def prepare(root,local_dir='/content/cifar100c'):
    root=Path(root);downloads=root/'downloads';downloads.mkdir(parents=True,exist_ok=True)
    archive=downloads/'CIFAR-100-C.tar';partial=downloads/'CIFAR-100-C.tar.part'
    if not archive.exists():
        for attempt in range(3):
            have=partial.stat().st_size if partial.exists() else 0
            try:
                headers={'Range':f'bytes={have}-'} if have else {}
                with requests.get(URL,headers=headers,stream=True,timeout=(30,180)) as response:
                    if response.status_code==416 and have and checksum(partial)==MD5:partial.replace(archive);break
                    response.raise_for_status()
                    if have and response.status_code==206:
                        if not response.headers.get('Content-Range','').startswith(f'bytes {have}-'):raise RuntimeError('Unexpected HTTP resume range')
                        mode='ab'
                    else:mode='wb';have=0
                    reported=have
                    with partial.open(mode) as f:
                        for block in response.iter_content(chunk_size=8*1024*1024):
                            if block:
                                f.write(block);have+=len(block)
                                if have-reported>=128*1024*1024:
                                    print(f'Archive downloaded: {have/1e9:.2f} GB',flush=True);reported=have
                if checksum(partial)!=MD5:raise RuntimeError('Archive checksum mismatch; preserve the partial file for inspection rather than using it')
                partial.replace(archive);break
            except requests.RequestException:
                if attempt==2:raise
                print('Network interrupted; retrying/resuming download...',flush=True);time.sleep(2)
    if not archive.exists() or checksum(archive)!=MD5:raise RuntimeError('Official archive MD5 verification failed')
    print('Official archive MD5 verified.',flush=True)
    dest=Path(local_dir);dest.mkdir(parents=True,exist_ok=True);needed={c+'.npy' for c in CORRUPTIONS}|{'labels.npy'}
    with tarfile.open(archive,'r:*') as tar:
        for member in tar:
            base=Path(member.name).name
            if base not in needed or not member.isfile():continue
            target=dest/base
            if target.exists() and target.stat().st_size==member.size:continue
            source=tar.extractfile(member)
            if source is None:raise RuntimeError('Missing archive member '+base)
            tmp=Path(str(target)+'.tmp')
            with source,tmp.open('wb') as f:shutil.copyfileobj(source,f,8*1024*1024)
            if tmp.stat().st_size!=member.size:raise RuntimeError('Truncated extraction '+base)
            os.replace(tmp,target);print('Extracted:',base,flush=True)
    if not all((dest/f).exists() for f in needed):raise RuntimeError('Missing required arrays after extraction')
    (dest/'verified_archive.json').write_text(json.dumps(dict(url=URL,md5=MD5,archive=str(archive)),indent=2))
    return str(dest)
