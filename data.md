# EViM Dataset

E-MAPS trains on three event datasets: N-ImageNet and DSEC-Detection, which together form EViM, plus the EOS dataset. 

EViM evaluation protocol is built upon DSEC (see below).

## Source datasets

Download the datasets below and set their roots in the training configs (`configs/stage1/dataset_config.json`, `configs/stage2/dataset_config.json`).

### N-ImageNet

Download the N-ImageNet event recordings from the official repository: [82magnolia/n_imagenet](https://github.com/82magnolia/n_imagenet). The EViM annotations for N-ImageNet (used in the Stage I knowledge-transfer bootstrapping) are here:

- [EViM N-ImageNet annotations](https://drive.google.com/file/d/1rfcVka5SZFMUVPUUcXjvZxCAPGyR4Hzj/view?usp=sharing)

### DSEC

Download DSEC-Detection from the official repository: [uzh-rpg/dsec-det](https://github.com/uzh-rpg/dsec-det) (data hosted at [dsec.ifi.uzh.ch](https://dsec.ifi.uzh.ch)). The EViM annotations for DSEC are here:

- Download [EViM DSEC annotations here (training only)](https://drive.google.com/file/d/1d1Ve2Ysk4WzLzKAXvO20yfTWo3xCYTlp/view?usp=sharing). This holds only training and validation annotations for DSEC. In the file, sequences tagged "split": "test" are the held-out validation set (zurich_city_16a–21a).

- For the EViM benchmark evaluation, use the following annotations (Download [`EViM_DSEC_Eval.json`](https://drive.google.com/file/d/1oATPb24TvKxRpn3_jf40o-oaeheVzI0o/view?usp=sharing)).

### EOS

Download the [EOS](https://drive.google.com/file/d/1qGugNiY3dMWgFwxYXurAJ4L_xjhq8SMQ/view?usp=share_link) dataset and organize it as:

```
EventData/
  00001/
    e2vid_images/  event_5/  event_image/  event_label_format/  event_ori/  rgb_image/
  00002/
    ...
  data.json
  event_train.txt
  event_test.txt
```

## Training data configuration

| Key | Meaning |
|---|---|
| `type` | `n-imagenet`, `dsec` or `eos` |
| `event_root` | root of the event streams |
| `rgb_root` | root of the paired RGB frames |
| `ann_root` / `ann_json`  | annotations for that source |
| `timestamps_root` | DSEC frame timestamps |
| `weight` | sampling weight in the mixed loader |
| `image_size` | training resolution |
| `sensor_shape` | event sensor resolution, `[H, W]` |

## Validation (training)

Validation uses the N-ImageNet validation split, the EOS test split and DSEC validation split (EOS and N-ImageNet are not used for benchmark evaluation).

The same validation protocol is used for all fine-tuned baselines.

## Evaluation

`evim/eval.py` scores VOS (Video Object Segmentation) task on the EViM500, EViM1000 and EViM-HM benchmarks. 

This evaluation needs the DSEC test sequences (as specified above) and the annotations (Download [`EViM_DSEC_Eval.json`](https://drive.google.com/file/d/1oATPb24TvKxRpn3_jf40o-oaeheVzI0o/view?usp=sharing)).

```
EViM_DSEC_Eval.json                EViM evaluation annotations
evim/benchmarks/evim500.json       EViM500 clip list
evim/benchmarks/evim1000.json      EViM1000 clip list
evim/benchmarks/evimhm.json        EViM-HM clip list
<dsec-root>/test/<sequence>/events/left/events.h5
```

Move timestamps from DSEC to a common folder for the evaluator:
```bash
for d in $DSEC_ROOT/test/*/; do
    s=$(basename $d); mkdir -p evim/timestamps/test/$s; cp $d/images/timestamps.txt evim/timestamps/test/$s/
done
```

### Run

```bash
python evim/eval.py --benchmark evim500 \
    --checkpoint /path/checkpoint_best.pth \
    --dsec-root /path/DSEC \
    --ann-file /path/EViM_DSEC_Eval.json \
    --output-dir work_dirs/evim500
```

`--benchmark` is `evim500`, `evim1000` or `evimhm`.

