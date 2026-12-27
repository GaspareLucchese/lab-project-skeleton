import os
import shutil
import requests
from zipfile import ZipFile
from io import BytesIO

dataset_url = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'
extract_dir = 'dataset'

if not os.path.exists(f'{extract_dir}/tiny-imagenet-200'):
    print('Downloading TinyImageNet...')
    response = requests.get(dataset_url)
    if response.status_code == 200:
        with ZipFile(BytesIO(response.content)) as zip_file:
            zip_file.extractall(extract_dir)
        print('Download and extraction complete!')

# Riorganizzazione cartella val (dal tuo Lab 2)
val_dir = f'{extract_dir}/tiny-imagenet-200/val'
val_images_dir = f'{val_dir}/images'

if os.path.exists(val_images_dir):
    with open(f'{val_dir}/val_annotations.txt') as f:
        for line in f:
            fn, cls, *_ = line.split('\t')
            os.makedirs(f'{val_dir}/{cls}', exist_ok=True)
            shutil.copyfile(f'{val_images_dir}/{fn}', f'{val_dir}/{cls}/{fn}')
    shutil.rmtree(val_images_dir)
    print('Validation folder reorganized!')