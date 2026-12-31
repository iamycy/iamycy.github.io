---
title: 'Temporal Parallelisation for Differentiable Vocal Tract Models'
date: 2027-01-01
permalink: /posts/2027/01/01/parallel-vocaltrax/
tags:
  - waveguide
  - scientific computing
  - pytorch
  - state-space model
---

Long time no update.
2026 was a busy and challenging year for me, with no publications.
My [last blogpost](/posts/2025/06/28/unroll-ssm/) later grew into a package called [PhilTorch](https://github.com/yoyolicoris/philtorch), which has been my main open source project since then.
(I gave a talk about it at ADC 2025: [YouTube](https://youtu.be/Br5QhU_08Po).)
I also got distracted from voice synthesis research for a while and only recently started to catch up with it.
Meanwhile, there have been more and more exciting developments in differentiable vocal tract models, mostly on the physical side of things, like Kelly-Lochbaum models and differential equations describing how sound waves travel in the vocal tract.

One of the main lines of work is based on [VocalTrax](https://vocaltrax.media.mit.edu/) from MIT, a JAX implementation of the well-known [Pink Trombone](https://dood.al/pinktrombone), which uses the Kelly-Lochbaum cylindrical vocal tract model.
The wave propagation is sequential in nature, so the original implementation wasn't fast on the GPU, and GPU speed is crucial in machine learning workflows.
[Convolutional VocalTrax](https://arxiv.org/abs/2611.17181) parallelised it in the frequency domain, so the number of sequential steps was reduced to the number of sections in the vocal tract model.
[Chen et al.](https://people.csail.mit.edu/echen/vocal-tract/) also simulate the vocal tract in the frequency domain, using short-time windows.
The downside of these methods is that they rely on short-time approximations, which can introduce errors when the model varies sample by sample, as I always emphasise in my work.
In this blogpost, I'll talk about my approach to parallelising VocalTrax over time.


## Kelly-Lochbaum scattering junction

The Kelly-Lochbaum model treats the vocal tract as a series of cylindrical sections.
In each section, one wave travels towards the lips and another towards the glottis.
At the junction between two sections, part of each wave passes through and the rest is reflected, controlled by the reflection coefficient \\(k \in [-1, 1]\\).
It's computed from the areas of the two sections, so it changes over time as the vocal tract moves.
(For a nice overview of this kind of model, see my colleague's work [Four Decades of Digital Waveguides](https://arxiv.org/abs/2604.12878).)

![Kelly-Lochbaum scattering junction](https://ccrma.stanford.edu/~jos/pasp/img248_2x.png)
*Kelly-Lochbaum scattering junction, from [Julius O. Smith III](https://ccrma.stanford.edu/~jos/pasp/Kelly_Lochbaum_Scattering_Junctions.html).*

A wave takes one step \\(T\\) to travel through a section, so each section is a unit delay.
I'll use \\(n\\) as the discrete-time index, and \\(f_i^+[n]\\) and \\(f_i^-[n]\\) are the right- and left-going waves at the output of the delays in section \\(i\\) (\\(f_i^+(t-T)\\) and \\(f_i^-(t)\\) in the figure).
The junction \\(i\\) between section \\(i-1\\) and \\(i\\) is then

$$
\begin{bmatrix}
    f_{i-1}^-[n+1] \\
    f_i^+[n+1]
\end{bmatrix}
= \begin{bmatrix}
    k_i[n] & 1 - k_i[n] \\
    1 + k_i[n] & -k_i[n]
\end{bmatrix}
\begin{bmatrix}
    f_{i-1}^+[n] \\
    f_i^-[n]
\end{bmatrix}
= \mathbf{A}_i[n]
\begin{bmatrix}
    f_{i-1}^+[n] \\
    f_i^-[n]
\end{bmatrix}.
$$

Notice that the outputs of one junction become the inputs of the neighbouring junctions at the next time step.
To get a complete recursion for the whole vocal tract, we need a bigger transition matrix that accounts for all the junctions and sections.

## The whole vocal tract

![Unit-delay waveguide filter](https://ccrma.stanford.edu/~jos/pasp/img252_2x.png)
*A chain of junctions, from [Julius O. Smith III](https://ccrma.stanford.edu/~jos/pasp/Ladder_Waveguide_Filters.html).*

With \\(M\\) sections, there are \\(M-1\\) junctions in between, plus the glottis (\\(i=0\\)) and the lips (\\(i=M\\)), which only reflect:

$$
\begin{align}
f_0^+[n+1] &= -k_0[n] f_0^-[n] + x[n] \\
f_{M-1}^-[n+1] &= k_M[n] f_{M-1}^+[n],
\end{align}
$$

where \\(x[n]\\) is the glottal source.
Each section has two delays, so we have \\(2M\\) states and a \\(2M \times 2M\\) transition matrix.
It looks like this:

$$
\begin{align}
\begin{bmatrix}
    f_0^+[n+1] \\ f_0^-[n+1] \\ f_1^+[n+1] \\ f_1^-[n+1] \\ \vdots \\ f_{M-2}^+[n+1] \\ f_{M-2}^-[n+1] \\ f_{M-1}^+[n+1] \\ f_{M-1}^-[n+1]
\end{bmatrix}
&= \begin{bmatrix}
    0 & -k_0[n] & 0 & 0 & \cdots & 0 & 0 & 0 & 0 \\
    k_1[n] & 0 & 0 & 1-k_1[n] & \cdots & 0 & 0 & 0 & 0 \\
    1+k_1[n] & 0 & 0 & -k_1[n] & \cdots & 0 & 0 & 0 & 0 \\
    0 & 0 & k_2[n] & 0 & \ddots & 0 & 0 & 0 & 0 \\
    \vdots & \vdots & \vdots & \ddots & \ddots & \ddots & \vdots & \vdots & \vdots \\
    0 & 0 & 0 & 0 & \ddots & 0 & -k_{M-2}[n] & 0 & 0 \\
    0 & 0 & 0 & 0 & \cdots & k_{M-1}[n] & 0 & 0 & 1-k_{M-1}[n] \\
    0 & 0 & 0 & 0 & \cdots & 1+k_{M-1}[n] & 0 & 0 & -k_{M-1}[n] \\
    0 & 0 & 0 & 0 & \cdots & 0 & 0 & k_M[n] & 0
\end{bmatrix}
\begin{bmatrix}
    f_0^+[n] \\ f_0^-[n] \\ f_1^+[n] \\ f_1^-[n] \\ \vdots \\ f_{M-2}^+[n] \\ f_{M-2}^-[n] \\ f_{M-1}^+[n] \\ f_{M-1}^-[n]
\end{bmatrix}
+ \begin{bmatrix}
    1 \\ 0 \\ 0 \\ 0 \\ \vdots \\ 0 \\ 0 \\ 0 \\ 0
\end{bmatrix} x[n] \\
&= \mathbf{h}[n+1] = \mathbf{A}[n] \mathbf{h}[n] + \mathbf{B} x[n].
\end{align}
$$

The output is the wave arriving at the lips, \\(f_{M-1}^+[n]\\).

As you can see, the last equation is just a time-varying state-space model (SSM), so it can be computed with parallel scan, and the results are exact.
I talked about the time-invariant case in my [last blogpost](/posts/2025/06/28/unroll-ssm/), and [PhilTorch](https://github.com/yoyolicoris/philtorch) supports the time-varying one.

## Splitting it into two

Moreover, this scattering structure has an interesting property: its states can be split into two groups that stay separate if we look at every two steps.
Let's put the waves arriving at the even junctions into \\(\mathbf{h}_e\\) and the ones arriving at the odd junctions into \\(\mathbf{h}_o\\).
I'll assume \\(M\\) is even, since Pink Trombone uses \\(M = 44\\), but it works similarly for odd \\(M\\):

$$
\mathbf{h}_e[n] = \begin{bmatrix}
    f_0^-[n] \\ f_1^+[n] \\ f_2^-[n] \\ \vdots \\ f_{M-2}^-[n] \\ f_{M-1}^+[n]
\end{bmatrix}, \quad
\mathbf{h}_o[n] = \begin{bmatrix}
    f_0^+[n] \\ f_1^-[n] \\ f_2^+[n] \\ \vdots \\ f_{M-2}^+[n] \\ f_{M-1}^-[n]
\end{bmatrix}.
$$

After reordering, the new state-space recurrence becomes:

$$
\begin{align}
\begin{bmatrix}
    \mathbf{h}_e[n+1] \\
    \mathbf{h}_o[n+1]
\end{bmatrix}
&= \left[\begin{array}{ccccc|cccc}
    & & & & & \mathbf{A}_1[n] & & & \\
    & & \mathbf{0} & & & & \mathbf{A}_3[n] & & \\
    & & & & & & & \ddots & \\
    & & & & & & & & \mathbf{A}_{M-1}[n] \\
    \hline
    -k_0[n] & & & & & & & & \\
    & \mathbf{A}_2[n] & & & & & & & \\
    & & \ddots & & & & \mathbf{0} & & \\
    & & & \mathbf{A}_{M-2}[n] & & & & & \\
    & & & & k_M[n] & & & &
\end{array}\right]
\begin{bmatrix}
    \mathbf{h}_e[n] \\
    \mathbf{h}_o[n]
\end{bmatrix}
+ \begin{bmatrix}
    \mathbf{0} \\
    \mathbf{B}_o
\end{bmatrix} x[n] \\
&= \begin{bmatrix}
    \mathbf{0} & \mathbf{A}_o[n] \\
    \mathbf{A}_e[n] & \mathbf{0}
\end{bmatrix}
\begin{bmatrix}
    \mathbf{h}_e[n] \\
    \mathbf{h}_o[n]
\end{bmatrix}
+ \begin{bmatrix}
    \mathbf{0} \\
    \mathbf{B}_o
\end{bmatrix} x[n],
\end{align}
$$

where \\(\mathbf{B}_o = [1, 0, \dots, 0]^\top\\).
\\(\mathbf{A}_e[n]\\) has all the even junctions and \\(\mathbf{A}_o[n]\\) has all the odd ones, and the outputs of one half are the inputs to the other half at the next step.
If we multiply the transition matrices of two consecutive steps, we get

$$
\begin{bmatrix}
    \mathbf{0} & \mathbf{A}_o[n+1] \\
    \mathbf{A}_e[n+1] & \mathbf{0}
\end{bmatrix}
\begin{bmatrix}
    \mathbf{0} & \mathbf{A}_o[n] \\
    \mathbf{A}_e[n] & \mathbf{0}
\end{bmatrix}
= \begin{bmatrix}
    \mathbf{A}_o[n+1]\mathbf{A}_e[n] & \mathbf{0} \\
    \mathbf{0} & \mathbf{A}_e[n+1]\mathbf{A}_o[n]
\end{bmatrix},
$$

which is block diagonal, so the two halves never mix.
This means we can run two steps at a time and get two separate SSMs, one for the even samples (\\(n = 2\bar{n}\\)) and one for the odd samples (\\(n = 2\hat{n}+1\\)).

For the even samples, let \\(\bar{\mathbf{h}}[\bar{n}] = \mathbf{h}_e[2\bar{n}]\\) and \\(\bar{x}[\bar{n}] = x[2\bar{n}]\\):

$$
\begin{align}
\bar{\mathbf{h}}[\bar{n}+1] &= \left(\mathbf{A}_o[2\bar{n}+1]\mathbf{A}_e[2\bar{n}]\right) \bar{\mathbf{h}}[\bar{n}] + \left(\mathbf{A}_o[2\bar{n}+1]\mathbf{B}_o\right) \bar{x}[\bar{n}] \\
f_{M-1}^+[2\bar{n}] &= \begin{bmatrix} 0 & \cdots & 0 & 1 \end{bmatrix} \bar{\mathbf{h}}[\bar{n}].
\end{align}
$$

For the odd samples, let \\(\hat{\mathbf{h}}[\hat{n}] = \mathbf{h}_o[2\hat{n}]\\) and \\(\hat{x}[\hat{n}] = x[2\hat{n}+1]\\):

$$
\begin{align}
\hat{\mathbf{h}}[\hat{n}+1] &= \left(\mathbf{A}_e[2\hat{n}+1]\mathbf{A}_o[2\hat{n}]\right) \hat{\mathbf{h}}[\hat{n}] + \mathbf{B}_o \hat{x}[\hat{n}] \\
f_{M-1}^+[2\hat{n}+1] &= \left(\begin{bmatrix} 0 & \cdots & 0 & 1 \end{bmatrix} \mathbf{A}_o[2\hat{n}]\right) \hat{\mathbf{h}}[\hat{n}].
\end{align}
$$

The output is the last element of \\(\mathbf{h}_e\\), so for the odd samples we need an extra \\(\mathbf{A}_o[2\hat{n}]\\) to get there from \\(\mathbf{h}_o\\).

So the \\(2M \times 2M\\) SSM is actually two \\(M \times M\\) SSMs running in parallel on the subsampled input.
Compared to running parallel scan on the original SSM, the matrix multiplications are about 8 times cheaper, and the matrices take 4 times less memory.

This works because in this one-dimensional waveguide, a wave can only return to a junction by going back through the same sections, so the total number of steps for a round trip is always even.
Thus, the waves from the even and odd input samples never arrive at the same junction at the same time.

## VocalTrax in PyTorch

Based on the above idea, I re-implemented VocalTrax in PyTorch using PhilTorch (with the help of Claude), and the code is available at [vocaltrax-torch](https://github.com/yoyolicoris/vocaltrax-torch).
Here are the time and peak GPU memory for the forward and backward pass of the vocal tract on a 4.5-second audio, using an RTX 5060 Ti and an i7-7700K:

| Implementation | Backend            | Device | Time    | Memory  |
| -------------- | ------------------ | ------ | ------- | ------- |
| PyTorch        | `philtorch`        | GPU    | 0.186 s | 10.5 GB |
| JAX            | `associative_scan` | GPU    | 0.216 s | 11.8 GB |
| PyTorch        | `associative_scan` | GPU    | 0.284 s | 13.4 GB |
| JAX            | `scan`             | GPU    | 3.07 s  | 0.3 GB  |
| JAX            | `scan`             | CPU    | 0.230 s | –       |

`scan` is the original implementation, and `associative_scan` is the built-in parallel scan of each framework.
The parallel versions use a lot more memory (less than 1GB on the CPU), but the speed-up on the GPU is significant.

## References

1. Chin-Yun Yu and György Fazekas, [Accelerating Automatic Differentiation of Direct Form Digital Filters](https://openreview.net/forum?id=ZhwIyvtBNB), DiffSys Workshop at EurIPS, 2025. (PhilTorch)
2. Luke Mo, Manuel Cherep, Nikhil Singh, Quinn Langford, and Pattie Maes, [Articulatory Synthesis of Speech and Diverse Vocal Sounds via Optimization](https://vocaltrax.media.mit.edu/), Audio Imagination: NeurIPS 2024 Workshop, 2024. (VocalTrax)
3. Neil Thapen, [Pink Trombone](https://dood.al/pinktrombone), 2017.
4. Yongyi Zang, Debasish Ray Mohapatra, Randal Leistikow, and Perry R. Cook, [Convolutional VocalTrax: Replacing Backpropagation Through Time with Convolution in Differentiable Articulatory Synthesis](https://arxiv.org/abs/2611.17181), arXiv:2611.17181, 2026.
5. Smule Labs, [Inside Voice: analysis by synthesis with a differentiable vocal tract](https://labs.smule.com/blog/inside-voice/#convolutional-vocaltrax), blogpost, 2026.
6. Eric M. Chen, Jin Woo Lee, and Vincent Sitzmann, [Reconstructing the Vocal Tract with Differentiable Acoustic Simulation](https://people.csail.mit.edu/echen/vocal-tract/), NeurIPS, 2026.
7. Pablo Tablas de Paula, Julius O. Smith III, Vesa Välimäki, and Joshua D. Reiss, [Four Decades of Digital Waveguides](https://arxiv.org/abs/2604.12878), arXiv:2604.12878, 2026.
8. Julius O. Smith III, [Physical Audio Signal Processing](https://ccrma.stanford.edu/~jos/pasp/), W3K Publishing, 2010.
