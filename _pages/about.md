---
permalink: /
title: "About me"
excerpt: "About me"
author_profile: true
redirect_from: 
  - /about/
  - /about.html
---

I’m a final-year PhD student in the [UKRI Centre for Doctoral Training in Artificial Intelligence and Music](https://www.aim.qmul.ac.uk/) programme at C4DM, Queen Mary University of London, supervised by Dr. [György Fazekas](https://www.qmul.ac.uk/eecs/people/profiles/fazekasgyorgy.html).
My current PhD theme is about leveraging deep generative models and signal processing techniques for controllable and expressive voice synthesis.
During my PhD, I did research internships at Reality Labs Research, Meta (2026) and Sony AI (2024).

My research interests include all aspects of audio signal processing, music information retrieval, binaural audio, generative modelling, and machine learning.

## Research projects

### Differentiable DSP and audio effects

- [philtorch](https://github.com/yoyolicoris/philtorch): efficient implementation of various linear filtering operations in PyTorch.
- [torchlpc](https://github.com/DiffAPF/torchlpc) (deprecated, use philtorch): efficient implementation of differentiable time-varying linear prediction synthesis in PyTorch.
- [torchcomp](https://github.com/DiffAPF/torchcomp): efficient implementation of a differentiable feed-forward compressor in PyTorch.
- [diffvox](https://github.com/SonyResearch/diffvox): a set of differentiable audio effects for vocal processing in PyTorch ([demo](https://huggingface.co/spaces/yoyolicoris/diffvox)).
- [4A-2A](https://github.com/aim-qmul/4a2a): an audio plugin that emulates the LA-2A levelling amplifier.

### Voice synthesis

- [golf](https://iamycy.github.io/golf2-demo/): a light-weight neural voice synthesiser with glottal-flow models and differentiable time-varying linear prediction synthesis.

### Diffusion models for audio inverse problems

- [diffwave-sr](https://iamycy.github.io/diffwave-sr/): unsupervised speech super-resolution (bandwidth extension) using posterior sampling in diffusion models.
- [duet-svs-diffusion](https://github.com/iamycy/duet-svs-diffusion): unsupervised duet singing voice separation using posterior sampling in diffusion models.

### Pitch, phase and spatial audio

- [rin](https://github.com/iamycy/rin): pitch smoothing using relative interval networks.
- [hrtf-ilp](https://github.com/iamycy/hrtf-ilp): time-of-arrival and phase estimation of head-related transfer functions.

## Open source

I love making contributions on GitHub.
Some of my projects are:

- [torchnmf](https://pytorch-nmf.readthedocs.io/): a package that can help build complex NMF models.
- [torch_specinv](https://spectrogram-inversion.readthedocs.io/): a collection of spectrogram inversion algorithms.
- [constant-memory-waveglow](https://zenodo.org/record/4353123): training waveglow with constant memory cost.
- [variational-diffwave](https://github.com/yoyolicoris/variational-diffwave): training DiffWave using unbiased ELBO.
- [kazane](https://github.com/yoyolicoris/kazane): simple sinc interpolation in PyTorch.
- [kamui](https://github.com/yoyolicoris/kamui): phase unwrapping using integer linear programming and network flow optimisation.

I'm also the main contributor to making [torchaudio.functional.lfilter](https://pytorch.org/audio/stable/functional.html#lfilter) differentiable.
To know what I'm working on at the moment, you can check out my [Kanban](https://github.com/users/yoyolicoris/projects/3/) on GitHub.

## Hackathons

- [Humpback Whale Sound Generator](https://huggingface.co/spaces/yoyolicoris/whale-sound-generator): a generative model for humpback whale sounds based on DDSP and PCA, started at the [4th Underwater Acoustics Hackathon](https://acoustics.ac.uk/4th-underwater-acoustics-hackathon/) (ICUA 2026).

## Background

Before I started my PhD, I was a research assistant at Academia Sinica and then did algorithm engineering at [HTC](https://www.htc.com/) and backend development at [Rayark Inc.](https://www.rayark.com/).
I also do independent research in my spare time.

## Beyond research

My hobbies are music, manga, anime, and vtubers.
My music taste is very broad and ranges from Heavy Metal, Djent, Post-Hardcore, to Happy Hardcore, Trance, Kawaii Future Bass, Ani-Song, Lo-Fi, Breakcore, etc.
I also made music (see my [portfolio](/music/) page) under the name **Y.C.Y**.

## Contact

If you want to contact me for any reason, you can reach me via email or X.
If you're interested in what I'm doing and want to support me, you can consider buying me a coffee on [GitHub](https://github.com/sponsors/yoyolicoris).
