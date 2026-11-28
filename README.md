# E-MAPS: Event-Based Promptable Video Segmentation with Memory-as-Prompt

**WACV 2027** | [Paper](https://arxiv.org/abs/2611.33017)

Adonay Demewez Gebremedhin, Mohamad Alansari, Wessam Shehieb, Muzammal Naseer, Hasan AlMarzouqi, Sajid Javed, Naoufel Werghi

## Summary

We study the task of event-based promptable video segmentation via knowledge transfer learning. We show event streams particularly benefit from prompting as they often get sparse and intermittent during low motion scenarios. We build Event Memory-as-Prompt Segmentation (E-MAPS), which learns RGB priors and transforms object memory to sparse prompts that are then fed into a segmentation decoder. To support this task and model we build the EViM dataset comprising of RGB-events-mask triplets built with a carefully designed semi-automatic annotation pipeline.

## Task

![Task](assets/task.png)

## Method

![Method](assets/method.png)

## TODO

- [x] Release dataset
- [ ] Release model code
- [ ] Release model checkpoint


## EViM Dataset

### Download Annotations

- [EViM N-ImageNet (Single images for knowledge transfer)](https://drive.google.com/file/d/1rfcVka5SZFMUVPUUcXjvZxCAPGyR4Hzj/view?usp=sharing)
- [EViM DSEC (Sequences for Video Object Segmentation)](https://drive.google.com/file/d/1P_u8-fHmuUS6GKgizlK8--NeCkz9gAW3/view?usp=drive_link)

### Source Datasets

EViM is built upon the following publicly available datasets:

- [N-ImageNet](https://github.com/82magnolia/n_imagenet)
- [DSEC-Detection](https://github.com/uzh-rpg/dsec-det)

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
