# Dataset directory — do not commit large files.

## COCO Setup

1. Download from https://cocodataset.org/:
   - `train2017.zip`, `val2017.zip`, `annotations_trainval2017.zip`

2. Extract into this structure:

```
data/coco/
├── train2017/
│   └── *.jpg
├── val2017/
│   └── *.jpg
└── annotations/
    ├── instances_train2017.json
    └── instances_val2017.json
```

3. Point `configs/dataset/coco.yaml` → `path: data/coco`

## Custom Dataset

See `configs/dataset/custom_template.yaml` and copy to your dataset name.
