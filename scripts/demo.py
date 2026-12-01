"""Minimal offline live-inference front end; requires real exported TorchScript models."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
import streamlit as st
import torch

ROOT=Path(__file__).resolve().parents[1]
st.set_page_config(page_title='Team 12: Compression and Confidence',layout='wide')
st.title('Shrinking the Giants: live inference')
st.caption('Newly uploaded input is evaluated live. A single image does not measure calibration.')

@st.cache_resource
def load_bundle():
    config=ROOT/'deployment.json'
    if not config.exists():
        raise FileNotFoundError('Create deployment.json and export your trained models first; no trained artifacts are supplied.')
    cfg=json.loads(config.read_text())
    classes=cfg['classes']
    if len(classes)!=100:raise ValueError('Expected CIFAR-100 class names in training order')
    models={}
    for entry in cfg['models']:
        path=ROOT/entry['path']
        model=torch.jit.load(str(path),map_location='cpu').eval()
        with torch.inference_mode():
            warm=model(torch.zeros(1,3,224,224))
        if tuple(warm.shape)!=(1,100):raise ValueError('Model output must be [1,100]')
        models[entry['name']]=(model,entry,path.stat().st_size)
    return models,classes

try:
    models,classes=load_bundle()
except Exception as error:
    st.error(str(error));st.stop()
st.success('Models are already loaded locally. No training or downloads occur in this app.')
file=st.file_uploader('Choose a new local image (or an instructor-supplied image)',type=['png','jpg','jpeg'])
if file is not None:
    try:image=Image.open(file).convert('RGB')
    except Exception as error:st.error(str(error));st.stop()
    condition=st.selectbox('Interactive perturbation',['Clean','Gaussian noise','Gaussian blur'])
    strength=st.slider('Strength',0.0,1.0,0.3)
    # All interactive inputs follow the benchmark's native-resolution processing.
    image=image.resize((32,32),Image.Resampling.BICUBIC)
    if condition=='Gaussian blur':image=image.filter(ImageFilter.GaussianBlur(radius=1.5*strength))
    if condition=='Gaussian noise':
        a=np.asarray(image,dtype=np.float32)/255
        a=np.clip(a+np.random.default_rng(12).normal(0,0.09*strength,a.shape),0,1)
        image=Image.fromarray((a*255).astype(np.uint8))
    st.image(image.resize((256,256),Image.Resampling.NEAREST),caption='Input used for every model')
    a=np.asarray(image.resize((224,224),Image.Resampling.BICUBIC),dtype=np.float32)/255
    x=torch.from_numpy(a.transpose(2,0,1)).unsqueeze(0)
    x=(x-torch.tensor([.485,.456,.406]).view(1,3,1,1))/torch.tensor([.229,.224,.225]).view(1,3,1,1)
    scaled=st.checkbox('Apply clean-validation fitted temperature',value=False)
    for column,(name,(model,entry,runtime_bytes)) in zip(st.columns(len(models)),models.items()):
        with column:
            st.subheader(name)
            with torch.inference_mode():logits=model(x)
            temperature=float(entry.get('temperature',1)) if scaled else 1.0
            if not np.isfinite(temperature) or temperature<=0:st.error('Invalid temperature');continue
            probs=torch.softmax(logits/temperature,dim=-1)[0]
            values,indices=probs.topk(3)
            st.write({classes[int(i)]:round(float(v),4) for v,i in zip(values,indices)})
            st.caption(f'CPU FP32 deployment file: {runtime_bytes/1e6:.3f} MB')
            if 'research_export_bytes' in entry:
                st.caption(f"Measured research storage artifact: {int(entry['research_export_bytes'])/1e6:.3f} MB")
    st.info('Unlabeled uploaded images have no measured accuracy/ECE. These predictions are not guaranteed to be calibrated for arbitrary photographs. The UI perturbation is illustrative, not a CIFAR-100-C severity replica.')
