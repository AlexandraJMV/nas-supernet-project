import pickle, os
from PIL import Image
import numpy as np

def unpickle(file):
    with open(file, 'rb') as fo:
        d = pickle.load(fo, encoding='bytes')
    return d

def convert_split(batch_files, out_dir, meta_path):
    meta = unpickle(meta_path)
    label_names = [x.decode() for x in meta[b'label_names']]
    os.makedirs(out_dir, exist_ok=True)
    for name in label_names:
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)

    idx = 0
    for f in batch_files:
        data = unpickle(f)
        imgs = data[b'data']
        labels = data[b'labels']
        for img, lab in zip(imgs, labels):
            arr = img.reshape(3, 32, 32).transpose(1, 2, 0)
            im = Image.fromarray(arr)
            label_name = label_names[lab]
            im.save(os.path.join(out_dir, label_name, f"{idx}.png"))
            idx += 1

# paths — EDIT according to your PC
SRC = "./data/cifar-10-batches-py"
DST = "./data/cifar10"

train_batches = [os.path.join(SRC, f"data_batch_{i}") for i in range(1,6)]
test_batch = [os.path.join(SRC, "test_batch")]

meta = os.path.join(SRC, "batches.meta")

convert_split(train_batches, os.path.join(DST,"train"), meta)
convert_split(test_batch, os.path.join(DST,"test"), meta)

print("Conversion completed ✔")
