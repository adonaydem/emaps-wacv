  <h1>
    <strong>E-MAPS: Event-Based Promptable Video Segmentation with Memory-as-Prompt</strong>
  </h1>

<p align="center">
  Adonay Demewez Gebremedhin, Mohamad Alansari, Wessam Shehieb, Muzammal Naseer, Hasan AlMarzouqi, Sajid Javed, Naoufel Werghi
</p>

<p align="center">
  <strong>WACV 2027 </strong> | <a href="https://arxiv.org/abs/2611.33017">Paper</a>
</p>




<p align="center">
  <img src="assets/evimhm_examples.gif" alt="Data" width="50%">
  <br>
  <sub><b>Data</b></sub>
</p>

<table align="center">
  <tr>
    <td align="center" width="50%">
      <a href="assets/task.png"><img src="assets/task.png" alt="Task" width="100%"></a>
      <br><sub><b>Task</b></sub>
    </td>
    <td align="center" width="50%">
      <a href="assets/method.png"><img src="assets/method.png" alt="Model" width="100%"></a>
      <br><sub><b>Model</b></sub>
    </td>
  </tr>
</table>

## Summary

We study the task of event-based promptable video segmentation via knowledge transfer learning. We show event streams particularly benefit from prompting as they often get sparse and intermittent during low motion scenarios. We build Event Memory-as-Prompt Segmentation (E-MAPS), which learns RGB priors and transforms object memory to sparse prompts that are then fed into a segmentation decoder. To support this task and model we build the EViM dataset comprising of RGB-events-mask triplets built with a carefully designed semi-automatic annotation pipeline.


## News

- **Dec 2026** — Dataset clarification: in the DSEC training annotations, sequences tagged `split: test` are the held-out **validation** set (`zurich_city_16a–21a`), matching the original DSEC-detection split.

## Installation

The setup was run on Python 3.11 with CUDA 12.1.

```bash
git clone https://github.com/adonaydem/emaps-wacv.git
cd emaps-wacv
conda create -n emaps python=3.11
conda activate emaps
pip install -r requirements.txt
```

## Dataset

The EViM dataset and its download links are documented in [data.md](data.md).

## Checkpoints

Download Checkpoint using this [link](https://drive.google.com/file/d/1ykOaS6IRheW9i1KpuNNB8I2GW2mQWxHa/view?usp=sharing).

## Training

E-MAPS is trained in two stages.

Download the TinySAM checkpoint using this [link](https://github.com/xinghaochen/TinySAM/releases/download/3.0/tinysam_42.3.pth), set the checkpoint paths inside each script, then run them in order. 

Stage I:
```bash
# stage I-a
bash scripts/train_stage1_ia.sh
# stage I-b
bash scripts/train_stage1_ib.sh
```

Stage II:
```bash
bash scripts/train_stage2.sh
```

## Evaluation

`evim/eval.py` scores VOS (Video Object Segmentation) on the EViM500, EViM1000 and EViM-HM benchmarks.

```bash
python evim/eval.py --benchmark evim500 \
    --checkpoint /path/checkpoint_best.pth \
    --dsec-root /path/DSEC \
    --ann-file /path/EViM_DSEC_Eval.json \
    --output-dir work_dirs/evim500
```

See [data.md](data.md) for the evaluation data setup.

## Acknowledgements

E-MAPS is built upon [TinySAM](https://github.com/xinghaochen/TinySAM) and [ECOS](https://github.com/BIT-Vision/ECOS), we thank the authors for their contributions.

## LICENSE

This work is under the Apache License 2.0.
EViM annotations are derived from [N-ImageNet](https://github.com/82magnolia/n_imagenet) and [DSEC-Detection](https://github.com/uzh-rpg/dsec-det). Any derivative materials remain governed by their respective upstream licenses (see [third_party_licenses/](third_party_licenses/)).

## Citation

```bibtex
@article{gebremedhin2026emaps,
  title={E-MAPS: Event-Based Promptable Video Segmentation with Memory-as-Prompt},
  author={Gebremedhin, Adonay Demewez and Alansari, Mohamad and Shehieb, Wessam and Naseer, Muzammal and AlMarzouqi, Hasan and Javed, Sajid and Werghi, Naoufel},
  journal={arXiv preprint arXiv:2611.33017},
  year={2026}
}
```
