---
title: "My NeurIPS 2026 Reading List: RL Post-Training, World Models, VLAs & RLVR"
date: 2026-12-12
description: "A prioritized reading list of 100 NeurIPS 2026 papers on RL post-training of robot policies, world models and world action models, VLAs, RL algorithms, and RLVR / GRPO vs PPO for LLMs, ranked from the abstracts of all 9,274 accepted papers with a model of my research interests, plus the related workshops in Sydney, Atlanta and Paris, and a CSV of every paper for making your own list."
summary: "I ranked all 9,274 NeurIPS 2026 papers against my group's research using their abstracts and kept a prioritized list of 100: RL post-training of VLAs and generative policies, world models, VLAs, RL algorithms, and RLVR / GRPO vs PPO, with OpenReview links, poster sessions and numbers at all three sites, and the related workshops. I'm also sharing every accepted paper with its abstract as one CSV, so you can make your own list."
category: Article
tags:
   - reinforcement-learning
   - robot-learning
   - vla
   - world-models
   - rlvr
   - neurips
author: Glen Berseth
authors: Glen Berseth
draft: false
layout: page
type: Reading List
titleShort: NeurIPS 2026 Reading List
cover: <img width="100%" src="/assets/projects/NeurIPS2026-reading-list.svg" alt="NeurIPS 2026 reading list, 9,274 papers ranked down to 100">
social:
   linkedin: https://www.linkedin.com/feed/update/urn:li:share:7537526270977359872/
   bluesky: https://bsky.app/profile/glenberseth.bsky.social/post/3n4i53ewuuv2n
---

# My NeurIPS 2026 Reading List

<div align="center"><img src="/assets/projects/NeurIPS2026-reading-list.svg" alt="Funnel from the 9,274 papers accepted at NeurIPS 2026 to 649 shortlisted and 100 on the reading list: 25 must read, 45 should read, and 30 nice to read" width="80%"></div>

NeurIPS 2026 has 9,274 accepted papers across three sites: Sydney, Atlanta, and Paris. Nobody is reading all of them, so I ranked them against my group's research and kept 100: **RL post-training of robot policies, world models and world action models, vision-language-action (VLA) models, RL algorithms, and RL with verifiable rewards (RLVR) / GRPO vs PPO for LLMs.** I'm sharing the list here in case it's useful to others.

Papers are grouped into **P0 (must read, 25 papers)**, **P1 (should read, 45)**, and **P2 (nice to read, 30)**. Each entry has a one-line summary written from the abstract, a link to the paper on OpenReview, and its poster: the site, the poster session, the poster number, and the hall. Times are local to each site.
- 74 papers on the list are in Sydney (Hall 1–4), 16 in Atlanta (Hall C1), and 10 in Paris (Palais des congrès, Poster Hall). Two are spotlights.
- The poster sessions are over, but every paper is on OpenReview. The workshops are on now: see [Workshops](#workshops) below.

**Download the list as BibTeX** for Paperpile, Zotero, Mendeley, or any reference manager: [all 100 papers](/assets/bib/NeurIPS_2026_reading_list.bib) · [P0 must read](/assets/bib/NeurIPS_2026_reading_list_P0.bib) · [P1 should read](/assets/bib/NeurIPS_2026_reading_list_P1.bib) · [P2 nice to read](/assets/bib/NeurIPS_2026_reading_list_P2.bib). Each entry includes the abstract, the OpenReview link, and the poster details.

**Make your own list:** every accepted paper, with its abstract, authors, site, session, poster number, and OpenReview and NeurIPS links, is in one CSV at [milarobotlearningcourse/neurips2026-papers](https://github.com/milarobotlearningcourse/neurips2026-papers).

<!--more-->

## P0 — Must Read

### RL Post-Training of VLAs & Generative Policies
- **Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning** — Zhou, Peng, Xu et al. — [OpenReview](https://openreview.net/forum?id=NYzL9idgNU) — *Atlanta Poster Session 5, **poster #A607**: Fri 12/11, 10:00 AM–1:00 PM EST, Hall C1*  
  Improves flow policies at test time with critic gradients, leaving the stable supervised training untouched.
- **FASTER: Value-Guided Sampling for Fast RL** — Dong, Swerdlow, Sadigh et al. — [OpenReview](https://openreview.net/forum?id=q3wZBBqRAC) — *Atlanta Poster Session 2, **poster #A702**: Wed 12/9, 4:30 PM–7:30 PM EST, Hall C1*  
  Treats best-of-N action sampling during denoising as an MDP to filter candidates early, cutting the cost of test-time scaling.
- **OGPO: Offline Goal-conditioned Policy Optimization for Recoverable Vision-Language-Action Models** — Gao, Wang, Zang et al. — [OpenReview](https://openreview.net/forum?id=UHGjizDGoH) — *Sydney Poster Session 5, **poster #S4617**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Offline goal-conditioned policy optimization for VLA post-training, so policies recover toward task progress after deviations.
- **LaST-R1: Reinforcing Robotic Manipulation via Adaptive Physical Latent Reasoning** — Chen, Yan, Liu et al. — [OpenReview](https://openreview.net/forum?id=F6zfe2l5Mk) — *Sydney Poster Session 5, **poster #S2412**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  RL post-training for latent-reasoning VLAs that jointly optimizes latent reasoning and actions.

### RL Algorithms: Goals, Exploration & Representations
- **Self-Supervised On-Policy Reinforcement Learning via Contrastive Proximal Policy Optimisation** — Osman, Abramowitz, Bergh et al. — [OpenReview](https://openreview.net/forum?id=A91croHbNN) — *Sydney Poster Session 3, **poster #S2711**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Brings contrastive (reward-free, goal-conditioned) RL on-policy with a PPO variant, including discrete actions.

### World Models & Video-Action Models
- **Masked Visual Actions for Unified World Modeling** — Alzayer, Huang, Chen et al. — [OpenReview](https://openreview.net/forum?id=VHMcZoypoo) — *Sydney Poster Session 1, **poster #S4819**: Tue 12/8, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Pixel-space action interface: revealing part of a trajectory turns a video model into a forward dynamics model or a planner.
- **DiT4DiT: Jointly Modeling Video Dynamics and Actions for Generalizable Robot Control** — Ma, Zheng, Wang et al. — [OpenReview](https://openreview.net/forum?id=KG3sjtKCP6) — *Sydney Poster Session 6, **poster #S2118**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Couples a video DiT with an action DiT; the policy reads the video model's hidden state rather than generating video.
- **Learning Visual Feature-Based World Models via Residual Latent Action** — Zhang, Xu, Tao et al. — [OpenReview](https://openreview.net/forum?id=zvJIeHOjvu) — *Atlanta Poster Session 5, **poster #A1002**: Fri 12/11, 10:00 AM–1:00 PM EST, Hall C1*  
  Feature-space world model built on residual latent actions, avoiding the blurry or collapsed predictions of direct regression.
- **RynnVLA-002: A Unified Vision-Language-Action and World Model** — CEN, Huang, Yuan et al. — [OpenReview](https://openreview.net/forum?id=2uT2MbEwuy) — *Sydney Poster Session 4, **poster #S2307**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  One autoregressive model that is both a VLA and a world model, each improving the other.
- **PointZero: 3D Point Track Completion for Learning Transferable 3D Dynamics** — Duisterhof, Zhang, Hung et al. — [OpenReview](https://openreview.net/forum?id=qPN2noamDW) — *Sydney Poster Session 1, **poster #S2500**: Tue 12/8, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  3D point-track completion as a pretraining objective for transferable 3D dynamics, without robot action labels.

### VLA Models & Adaptation
- **Beyond Data Scaling: Representation-Centric Continued Pre-training for Vision-Language-Action Models** — Yang, Wang, Chen et al. — [OpenReview](https://openreview.net/forum?id=1ZmDZUFxCk) — *Sydney Poster Session 3, **poster #S2412**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Representation-centric continued pre-training of the VLM backbone, to get more out of a fixed robot-data budget.
- **PriorVLA: Prior-Preserving Adaptation for Vision-Language-Action Models** — Guo, Xie, Chai et al. — [OpenReview](https://openreview.net/forum?id=uPe7n5ieyf) — *Sydney Poster Session 4, **poster #S2502**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Frozen prior expert plus a trained adaptation expert: fine-tunes VLAs without washing out pretrained priors.
- **Endowing Your Vision-Language-Action Model with a Predictive Mind** — Ding, Wang, Lin et al. — [OpenReview](https://openreview.net/forum?id=61rEbqQcpq) — *Paris Poster Session 4, **poster #P310**: Thu 12/10, 3:00 PM–5:00 PM CET, Palais des congrès Poster Hall*  
  Predictive representation learning that makes VLA backbone features anticipate action-conditioned scene changes.
- **NS-VLA: Towards Neuro-Symbolic Vision-Language-Action Models** — Zhu, Wu, Zhao et al. — [OpenReview](https://openreview.net/forum?id=qND6CCTUBW) — *Sydney Poster Session 5, **poster #S2501**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Neuro-symbolic VLA that extracts reusable symbolic primitives and is trained with online RL.
- **DynamicVLA: A Vision-Language-Action Model for Dynamic Object Manipulation** — Xie, Wen, Zheng et al. — [OpenReview](https://openreview.net/forum?id=0ltI4sHR1N) — *Sydney Poster Session 3, **poster #S2413**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Latency-aware 0.4B VLA with continuous inference and action streaming for manipulating moving objects.

### Human Video, Latent Actions & Data Generation
- **WorldComposer: Generative High-Fidelity Simulation with Digital Cousins for Generalizable Robot Learning and Evaluation** — Lu, Shen, Wang et al. — [OpenReview](https://openreview.net/forum?id=V3CffBnlPI) — *Sydney Poster Session 6, **poster #S2216**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Turns real panoramas into task-ready simulation scenes and generates "digital cousins" for robot training and evaluation.
- **METIS: Multi-Source Egocentric Training for Integrated Dexterous Vision-Language-Action Model** — Fu, Zhao, Chen et al. — [OpenReview](https://openreview.net/forum?id=BguCsbFUm9) — *Sydney Poster Session 5, **poster #S2419**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Dexterous VLA pretrained on multi-source egocentric human and robot data to close the human–robot gap.
- **FreeAct: Demonstration-Free Robot Adaptation via Action-Grounded Generated Videos** — Mo, Li, Song et al. — [OpenReview](https://openreview.net/forum?id=wNWxVVntG2) — *Sydney Poster Session 1, **poster #S2502**: Tue 12/8, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Demonstration-free VLA adaptation: generated videos are grounded into actions through a learned latent action space.
- **Learning Human-Intention Priors from Large-Scale Human Demonstrations for Robotic Manipulation** — Xie, Wang, Chen et al. — [OpenReview](https://openreview.net/forum?id=nOihANWetr) — *Sydney Poster Session 4, **poster #S2405**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Hierarchical VLA that learns human-intention priors from a 2.2M-episode dataset reconstructed from human videos.

### Imitation Learning & Policy Execution
- **When Does Interaction Help? Representational Tradeoffs in Value-Based Imitation Learning** — Viano, Moulin, Huang et al. — [OpenReview](https://openreview.net/forum?id=kRq9hKJYQU) — *Sydney Poster Session 2, **poster #S3209**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  When do interactive expert queries and value estimation help imitation learning when the learner can't represent the expert?

### Dexterity, Humanoids & Embodiment
- **Toward Physical Recursive Self-Improvement: A Call for Body-Control Co-Design for Humanoid Robot** — Liu, Yue, Kim et al. — [OpenReview](https://openreview.net/forum?id=ZHES5sAMwo) — *Sydney Poster Session 5, **poster #S4720**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Position paper: body–control co-design as a path to recursive self-improvement for humanoid robots.
- **Shared Modular Recurrence in Contextual MDPs for Universal Morphology Control** — Engwegen, Weltevrede, Horsch et al. — [OpenReview](https://openreview.net/forum?id=Gegwgu6VmY) — *Paris Poster Session 4, **poster #P144**: Thu 12/10, 3:00 PM–5:00 PM CET, Palais des congrès Poster Hall*  
  Recovers partially observed morphology context through shared modular recurrence for universal multi-robot control.
- **Learning Generalizable Hand-Object Tracking Control without Human Demonstrations** — Yu, Lin, Tsui et al. — [OpenReview](https://openreview.net/forum?id=RcH4CFYczG) — *Sydney Poster Session 6, **poster #S1015**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Hand–object tracking controllers learned from synthetic trajectories with RL, without human demonstrations.

### Benchmarks, Datasets & Positions
- **Agentick: A Unified Benchmark for General Sequential Decision-Making Agents** — Castanyer, Castro, Berseth — [OpenReview](https://openreview.net/forum?id=uQfa6HnJkS) — *Sydney Poster Session 6, **poster #S4324**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  A benchmark of 37 procedurally generated tasks behind one Gymnasium API, comparing RL, LLM, VLM, hybrid and human agents on common ground.
- **VLA-REPLICA: A Low-Cost, Reproducible Benchmark for Real-World Evaluation of Vision-Language-Action Models** — Huang, Zhang, Tang et al. — [OpenReview](https://openreview.net/forum?id=61KKW28Kgg) — *Atlanta Poster Session 5, **poster #A1104**: Fri 12/11, 10:00 AM–1:00 PM EST, Hall C1*  
  Low-cost real-world VLA benchmark built from off-the-shelf parts so any lab can replicate it.

## P1 — Should Read

### RL Post-Training of VLAs & Generative Policies
- **Reinforcing VLAs in Task-Agnostic World Models** — Wang, Yu, Zhang et al. — [OpenReview](https://openreview.net/forum?id=HhIHL25t1u) — *Sydney Poster Session 6, **poster #S3103**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  RL for VLAs inside task-agnostic world and reward models, without task-specific fine-tuning of either.
- **Failing Forward: Adaptive Failure-Informed Learning for Vision-Language-Action Models** — Zheng, Marri, Choudhuri et al. — [OpenReview](https://openreview.net/forum?id=3Kqyrxf0U4) — *Sydney Poster Session 3, **poster #S2409**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Uses a VLA's own failure rollouts as negative guidance for diffusion and flow VLA policies.
- **PAPO-VLA: Planning-Aware Policy Optimization for Vision-Language-Action Models** — Guo, Wang, Zheng et al. — [OpenReview](https://openreview.net/forum?id=s3ZEtW3nVE) — *Sydney Poster Session 4, **poster #S2401**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Policy optimization that focuses on the planning-critical actions in VLA execution.
- **SOLE-R1: Video-Language Reasoning as the Sole Reward for On-Robot Reinforcement Learning** — Schroeder, Weng, Schmeckpeper et al. — [OpenReview](https://openreview.net/forum?id=HvikTXllja) — *Sydney Poster Session 6, **poster #S2115**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  A video-language reasoning model as the sole dense reward for on-robot RL.

### RL Algorithms: Goals, Exploration & Representations
- **Self-Evolving Agents Should Build Internal and External Models of the World** — Vecchietti, Wijaya, Dong et al. — [OpenReview](https://openreview.net/forum?id=7rbDYy6sQn) — *Paris Poster Session 6, **poster #P139**: Fri 12/11, 3:00 PM–5:00 PM CET, Palais des congrès Poster Hall*  
  Position paper: self-evolving agents need internal and external world models for continual multi-agent RL.
- **Action Chunking Proximal Policy Optimization with Feedback Correction** — Hahn, Choi — [OpenReview](https://openreview.net/forum?id=CBSS9HNaVp) — *Atlanta Poster Session 5, **poster #A713**: Fri 12/11, 10:00 AM–1:00 PM EST, Hall C1*  
  PPO with a chunked actor and an ordinary state-value critic, plus feedback correction inside each chunk.
- **Implicit Goal Conditioning via Value Disaggregation** — Saxena, Goel, Venkataraman et al. — [OpenReview](https://openreview.net/forum?id=CB1gJdJWSh) — *Sydney Poster Session 2, **poster #S2914**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  A single subgoal-free policy that maximizes a combination of per-subgoal critics, for long-horizon tasks.
- **SEAR: Sample Efficient Action Chunking Reinforcement Learning** — Nagy, Celik, Gospodinov et al. — [OpenReview](https://openreview.net/forum?id=bTE6KrCVKn) — *Sydney Poster Session 5, **poster #S2909**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Sample-efficient online off-policy RL with action chunks, using a causal-transformer critic with multi-horizon targets.
- **Learning From Failures: Efficient Reinforcement Learning Control with Episodic Memory** — Miao, Zhou, Jianliang et al. — [OpenReview](https://openreview.net/forum?id=A47bmjG2gy) — *Sydney Poster Session 3, **poster #S2406**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  An episodic memory of past failures that stops robot RL from repeatedly falling into early terminations.
- **Meta-Reinforcement Learning with Zero-Shot Reinforcement Learning** — Grigsby, Agarwal, Lei et al. — [OpenReview](https://openreview.net/forum?id=FAb595Jqbg) — *Sydney Poster Session 3, **poster #S4604**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Extends behavior foundation models (zero-shot RL) to new rewards in new environments, as a competitor to meta-RL.
- **Contrastive Pretraining Scales Agentic Exploration** — Zymet — [OpenReview](https://openreview.net/forum?id=nO7QFPhYra) — *Atlanta Poster Session 1, **poster #A703**: Wed 12/9, 10:00 AM–1:00 PM EST, Hall C1*  
  Contrastive vs. non-contrastive pretraining for agents that must explore large action spaces.
- **Decoupling Exploration and Policy Optimization: Uncertainty Guided Tree Search for Hard Exploration** — Mhammedi, Cohan — [OpenReview](https://openreview.net/forum?id=DfrwtUhLEr) — *Sydney Poster Session 6, **poster #S4106**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Decouples exploration from policy optimization: uncertainty-guided tree search instead of intrinsic-reward RL.
- **Learning Process Rewards via Visitation Matching for Efficient RL** — Tsao, Wagenmaker, Levine — [OpenReview](https://openreview.net/forum?id=hKhu9x83el) — *Atlanta Poster Session 6, **poster #A606**: Fri 12/11, 4:30 PM–7:30 PM EST, Hall C1*  
  Dense process rewards from a discriminator between successful and failed trajectories' visitations.

### LLM RL: RLVR / GRPO vs PPO
- **Your Language Model is Its Own Critic: Reinforcement Learning with Value Estimation from Actor’s Internal States** — Choi, Lim, Ahn et al. — [OpenReview](https://openreview.net/forum?id=NbI2sR01d3) — *Sydney Poster Session 6, **poster #S2400**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Value baseline from the policy's own hidden states: PPO-style variance reduction without a critic or GRPO's group rollouts.
- **Unveiling Implicit Advantage Symmetry: Why GRPO Struggles with Exploration and Difficulty Adaptation** — yu, Chen, Liu et al. — [OpenReview](https://openreview.net/forum?id=L7H48b3yB6) — *Sydney Poster Session 4, **poster #S2708**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  GRPO's implicit advantage symmetry hinders exploring new correct solutions and fixes its focus on medium-difficulty prompts.
- **Is the Importance Ratio Necessary for Stable Reinforcement Learning in LLMs?** — Zhang, Kim, Kim et al. — [OpenReview](https://openreview.net/forum?id=T0HJLu9Gie) — *Sydney Poster Session 1, **poster #S2100**: Tue 12/8, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Drops importance ratios entirely: the trust region, not the IS correction, is what keeps GRPO stable.
- **Your Group-Relative Advantage Is Biased** — Yang, Chen, Wang et al. — [OpenReview](https://openreview.net/forum?id=X4PMPm6QA7) — *Paris Poster Session 4, **poster #P124**: Thu 12/10, 3:00 PM–5:00 PM CET, Palais des congrès Poster Hall*  
  The group-relative advantage is biased (too low on hard prompts, too high on easy ones); a history-aware reweighting fixes it.

### World Models & Video-Action Models
- **Dynin-Robotics: Omnimodal Unified Diffusion Vision-Language-Action Model** — Lee, Kim, Oh et al. — [OpenReview](https://openreview.net/forum?id=tvmfTQg0WL) — *Sydney Poster Session 6, **poster #S2209**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Omnimodal masked-diffusion model that predicts actions, next observations and goals in one shared trajectory model.
- **SpatialVAM: Spatial-Aware Multi-View Video Diffusion as a Data-Efficient Robot Policy** — Li, Chen, Xu et al. — [OpenReview](https://openreview.net/forum?id=Yg9wmxxbDb) — *Sydney Poster Session 2, **poster #S2516**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  3D video-action model that predicts multi-view heatmap and RGB videos for data-efficient policies.
- **A Latent World-Action Model with Jointly Aligned Reasoning** — Luo, Zhang, Feng et al. — [OpenReview](https://openreview.net/forum?id=ray5fCkxmm) — *Sydney Poster Session 2, **poster #S2612**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  World-action model that predicts the future in a latent space aligned with reasoning, not pixels.
- **Reconstruction or Semantics? What Makes a Latent Space Useful for Robotic World Models** — Nilaksh, Jha, Zholus et al. — [OpenReview](https://openreview.net/forum?id=qHPOtzwRVy) — *Sydney Poster Session 4, **poster #S4319**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Reconstruction vs. semantic latent spaces for action-conditioned world models used to evaluate policies.
- **Action Images: End-to-End Policy Learning via Multiview Video Generation** — Zhen, Gao, Sun et al. — [OpenReview](https://openreview.net/forum?id=dvcWzyuusE) — *Atlanta Poster Session 2, **poster #A1311**: Wed 12/9, 4:30 PM–7:30 PM EST, Hall C1*  
  Policy learning as multi-view video generation, with actions rendered as images.
- **ForceLDM: A Force-aware Latent Dynamics Model for Contact-Rich Manipulation** — Tang, Li, Zhang et al. — [OpenReview](https://openreview.net/forum?id=0j9L12vSKx) — *Sydney Poster Session 6, **poster #S2107**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Force-aware latent dynamics model that anticipates contact for contact-rich manipulation.

### VLA Models & Adaptation
- **FineVLA: Fine-Grained Instruction Alignment for Steerable Vision-Language-Action Policies** — Hu, Huang, ZHANG et al. — [OpenReview](https://openreview.net/forum?id=Cq60zqtx7v) — *Sydney Poster Session 5, **poster #S2417**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Fine-grained instruction annotations that make VLAs steerable beyond task-level goals.
- **PACE: Progress Actively-internalized Conditioning Execution for Long-horizon Manipulation** — Ni, Chen, Yao et al. — [OpenReview](https://openreview.net/forum?id=o9KoW4HKv5) — *Sydney Poster Session 5, **poster #S2400**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  VLA that internalizes task progress so that it shapes action generation over long horizons.
- **A³-VLA: Automatic Perception-Guided Attention Alignment for Robot Manipulation** — Zhang, Zhang, Shen et al. — [OpenReview](https://openreview.net/forum?id=6dTRqK5RBh) — *Paris Poster Session 3, **poster #P194**: Thu 12/10, 11:00 AM–1:00 PM CET, Palais des congrès Poster Hall*  
  Aligns VLA attention with task-relevant regions derived from the manipulation process.

### Human Video, Latent Actions & Data Generation
- **LAFP: Preserving Latent Action Structure in Latent Policy Learning via Flow Matching** — Lyu, Bu, Huang et al. — [OpenReview](https://openreview.net/forum?id=oGzuQHMtXk) — *Sydney Poster Session 2, **poster #S1216**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Flow-matching latent policy that keeps the multimodal latent-action structure learned from video.
- **DeformGen: Dynamics-Based Topology Augmentation for Deformable Manipulation Policy Learning** — Lin, Zhang, Zhang et al. — [OpenReview](https://openreview.net/forum?id=qrVOx2oqXj) — *Sydney Poster Session 5, **poster #S2502**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Physics-based topology augmentation of demonstrations for deformable-object manipulation.
- **RoboExo: Structure-Guided Wrist-to-Exocentric Video Generation for Scalable Robot Learning** — Li, Hu, Li et al. — [OpenReview](https://openreview.net/forum?id=GHEHItQouU) — *Sydney Poster Session 5, **poster #S2410**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Generates exocentric views from wrist-camera videos, so UMI-style data can train VLAs.
- **RotVLA: Rotational Latent Action for Vision-Language-Action Model** — Li, Gong, Li et al. — [OpenReview](https://openreview.net/forum?id=VcnKuCNmo3) — *Sydney Poster Session 4, **poster #S2320**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Continuous SO(n) latent actions for cross-embodiment VLA pretraining.
- **Pose6DAug: Physically Plausible Multi-View Object Swapping for Robot Data Augmentation** — Lee, Park, Jeon et al. — [OpenReview](https://openreview.net/forum?id=97Qo8sjV7p) — *Sydney Poster Session 3, **poster #S2407**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Swaps novel objects into successful episodes to augment VLA data where the policy fails.

### Imitation Learning & Policy Execution
- **How to Instruct Your Robot: Dense Language Annotations Power Robot Policy Learning** — Kim, Wang, Acuna et al. — [OpenReview](https://openreview.net/forum?id=grxX3mAW7g) — *Sydney Poster Session 1, **poster #S2409**: Tue 12/8, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Which kinds of dense language annotation help robot policy learning from a fixed demonstration set.
- **DSSP: Diffusion State Space Policy  with Hierarchical Full-History Conditioning** — Guan, Hu, Fang et al. — [OpenReview](https://openreview.net/forum?id=aaSIMuY19G) — *Sydney Poster Session 2, **poster #S2517**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Diffusion policy conditioned on the full observation history through a state-space-model encoder.
- **DOCI: Deployment-Time Online Imitation Learning from Corrective Demonstrations** — Momeni, Liu — [OpenReview](https://openreview.net/forum?id=C1sXJuHXuz) — *Atlanta Poster Session 5, **poster #A1006**: Fri 12/11, 10:00 AM–1:00 PM EST, Hall C1*  
  Online imitation learning from corrective demonstrations during deployment, without retraining on all data.
- **Self-Supervised Keyframe Discovery for Horizon-Invariant Behavior Cloning** — Rath, Patil, Gopalan — [OpenReview](https://openreview.net/forum?id=FttcVlwwrf) — *Atlanta Poster Session 6, **poster #A311**: Fri 12/11, 4:30 PM–7:30 PM EST, Hall C1*  
  Self-supervised discovery of the key past frames for long-horizon behavior cloning.

### Hierarchy, Skills & Language-Guided Agents
- **Compositional Policy Optimization with Language Models** — Mao, Duan, Zhu — [OpenReview](https://openreview.net/forum?id=so8irbBgTF) — *Atlanta Poster Session 5, **poster #A602**: Fri 12/11, 10:00 AM–1:00 PM EST, Hall C1*  
  An LLM decomposes a task into subtasks, each with a generated dense reward and termination condition, for RL.
- **Joint Learning of Hierarchical Neural Options and Abstract World Model** — Piriyakulkij, Lehrach, Ellis et al. — [OpenReview](https://openreview.net/forum?id=lrgtf2HT4J) — *Sydney Poster Session 1, **poster #S3020**: Tue 12/8, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Jointly learns hierarchical neural options and an abstract world model, sample-efficiently.
- **Zero-Shot Instruction Following in RL via Structured LTL Representations** — Jackermeier, Giuri, Cloete et al. — [OpenReview](https://openreview.net/forum?id=ksQQI405BZ) — *Sydney Poster Session 2, **poster #S3012**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Structured LTL task representations for zero-shot instruction following in multi-task RL.
- **Few-shot Task Learning via Compositional Concept Inference** — Ye, Song, Du — [OpenReview](https://openreview.net/forum?id=feUnReGdA8) — *Sydney Poster Session 3, **poster #S1311**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Few-shot task learning by inferring compositional concepts (goals, relations, constraints) from demonstrations.
- **TGPO: Trace-Guided Policy Optimization for Robot Task Planning via Verifiable Subgoal Generation** — Liu, Li, Huang et al. — [OpenReview](https://openreview.net/forum?id=Q0SeSQbf7I) — *Sydney Poster Session 2, **poster #S2511**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  RL-trained LLM that writes verifiable PDDL subgoals for robot task planning.
- **Expanding LLM Agent Boundaries with Strategy-Guided Exploration** — Szot, Kirchhof, Attia et al. — [OpenReview](https://openreview.net/forum?id=VaJZqNyAXo) — *Sydney Poster Session 3, **poster #S4715**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  LLM agents explore with natural-language strategies instead of low-level actions.
- **Effect-Driven Skill Abstractions for Offline Reinforcement Learning** — Kılıç, Drexel, Ugur et al. — [OpenReview](https://openreview.net/forum?id=vLeZitFeKS) — *Sydney Poster Session 5, **poster #S2714**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Discrete skills quantized by their effect on the next state, for offline goal-conditioned RL.

### Dexterity, Humanoids & Embodiment
- **IDEAL: Interaction Dynamics and Force-Aware Learning for Dual-Humanoid Collaborative Manipulation** — Li, Zhang, Li et al. — [OpenReview](https://openreview.net/forum?id=JhPYWytFsc) — *Paris Poster Session 6, **poster #P191**: Fri 12/11, 3:00 PM–5:00 PM CET, Palais des congrès Poster Hall*  
  Imitation learning for two humanoids carrying objects together, with force-aware dynamics priors.

### Benchmarks, Datasets & Positions
- **AffordSim: A Scalable Data Generator and Benchmark for Affordance-Aware Robotic Manipulation** — Li, Xu, Sun et al. — [OpenReview](https://openreview.net/forum?id=e25kaYnRu0) — *Sydney Poster Session 4, **poster #S2507**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Affordance-aware simulated data generator and benchmark for manipulation.
- **LIBERO-PeRM: Benchmarking Personalized Robotic Manipulation** — Li, Tang, Gong et al. — [OpenReview](https://openreview.net/forum?id=oKf5hLCWWh) — *Atlanta Poster Session 5, **poster #A1106**: Fri 12/11, 10:00 AM–1:00 PM EST, Hall C1*  
  LIBERO-based benchmark for personalized manipulation preferences.

## P2 — Nice to Read

### RL Post-Training of VLAs & Generative Policies
- **Never Stop Learning: Test-Time Reinforcement Learning for Vision-Language-Action Models** — Yi, Jiang, Ma — [OpenReview](https://openreview.net/forum?id=K8Mci90pQk) — *Sydney Poster Session 1, **poster #S3509**: Tue 12/8, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Test-time RL for VLAs that balances exploration and exploitation over action chunks.
- **Diffusion Guidance Is a Controllable Policy Improvement Operator** — Frans, Park, Abbeel et al. — [OpenReview](https://openreview.net/forum?id=aQYvs5JZpu) — *Sydney Poster Session 3, **poster #S2720**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Classifier-free guidance of diffusion policies as a controllable policy improvement operator (CFGRL).

### RL Algorithms: Goals, Exploration & Representations
- **Representation Learning Enables Scalable Multitask Deep Reinforcement Learning** — Ceron, Li, Fujimoto et al. — [OpenReview](https://openreview.net/forum?id=WzURRKJgUx) — *Sydney Poster Session 4, **poster #S2711**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Representation learning, not planning, is what drives scalable multitask RL (MR.Q).
- **On the Convergence of Success Conditioning for Policy Optimization** — Brun, Sun — [OpenReview](https://openreview.net/forum?id=AV3w1FufSn) — *Sydney Poster Session 2, **poster #S1019**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Proves that success conditioning converges to an optimal policy and gives rates.
- **Instability of Meta-Learning Intrinsic Rewards for Policy Gradient Reinforcement Learning** — Jayakody, Rosati, Rajendran — [OpenReview](https://openreview.net/forum?id=fO6evIFLoV) — *Paris Poster Session 6, **poster #P137**: Fri 12/11, 3:00 PM–5:00 PM CET, Palais des congrès Poster Hall*  
  Meta-learned intrinsic rewards (LIRPG) fail with shared encoders in high-dimensional domains.
- **Inverting the Bellman Equation: From Q-Values to World Models** — Letcher, Fellows, Goldie et al. — [OpenReview](https://openreview.net/forum?id=ILIYkAejvy) — *Sydney Poster Session 4, **poster #S1006**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Goal-conditioned value functions implicitly encode a world model; P-learning extracts it.

### LLM RL: RLVR / GRPO vs PPO
- **Parameter Exploration for RLVR via Variational Learning** — Venkatkrishna, Daheim, Gurevych — [OpenReview](https://openreview.net/forum?id=p3hX7ae4x4) — *Sydney Poster Session 1, **poster #S2820**: Tue 12/8, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Parameter-space noise learned by variational learning as an exploration knob for RLVR.
- **Anatomy of Off-Policy Policy Gradient: Importance Sampling, KL Regularization, and Baselines** — Cao, Yuan, Xie — [OpenReview](https://openreview.net/forum?id=6QcGiRb4iq) — *Sydney Poster Session 2, **poster #S3115**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Which off-policy corrections (IS, KL, baselines) keep the optimum; links GRPO-style updates to Bellman residual minimization.
- **Credit Assignment with Resets in Language Model Reasoning** — Samanta, Magesh, Jain et al. — [OpenReview](https://openreview.net/forum?id=dffvGIN6Hu) — *Sydney Poster Session 6, **poster #S4208**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Resets to intermediate reasoning steps give finer credit assignment than one outcome reward per trajectory.
- **On the Primacy Bias in RLVR Training** — Phuc, Nguyen, Shojaee et al. — [OpenReview](https://openreview.net/forum?id=iYqWuTaHph) — *Atlanta Poster Session 4, **poster #A1012**: Thu 12/10, 4:30 PM–7:30 PM EST, Hall C1*  
  Primacy bias: RLVR sharpens easy problems, while the hard ones are what expand capability.
- **The Reasoning Boundary Paradox: How Reinforcement Learning Constrains Language Models** — Phuc, La, Nguyen et al. — [OpenReview](https://openreview.net/forum?id=gIIcM35wXp) — *Atlanta Poster Session 4, **poster #A1013**: Thu 12/10, 4:30 PM–7:30 PM EST, Hall C1*  
  Why RLVR shrinks pass@k: negative interference between problems and winner-take-all dynamics.
- **What are Key Factors for Updates in RL for LLM Reasoning?** — Wang, Wang, Luo et al. — [OpenReview](https://openreview.net/forum?id=8sh5hzkCxK) — *Paris Poster Session 6, **poster #P221**: Fri 12/11, 3:00 PM–5:00 PM CET, Palais des congrès Poster Hall*  
  The off-policy degree changes IS ratios and clipping, which decides which tokens dominate RLVR updates.
- **Follow the Winners: Conservative Policy Improvement with the Cross-Entropy Method for Critic-Free RFT** — Vries, Lawrence, Dai — [OpenReview](https://openreview.net/forum?id=znxdUBOoQP) — *Paris Poster Session 4, **poster #P146**: Thu 12/10, 3:00 PM–5:00 PM CET, Palais des congrès Poster Hall*  
  Critic-free RFT with the cross-entropy method; recovers GRPO and DPO through control as inference.
- **The Capability Frontier of GRPO** — Redrouthu, Stokes — [OpenReview](https://openreview.net/forum?id=RTt9K8h5PK) — *Atlanta Poster Session 3, **poster #A612**: Thu 12/10, 10:00 AM–1:00 PM EST, Hall C1*  
  GRPO's group size G sets a difficulty threshold (p ≈ ln2/G) below which prompts give no learning signal.

### World Models & Video-Action Models
- **JEPAGeneralist: Generalizing Action-Conditioned Latent World Models with Video Model Rewards** — Zhang, Li, He et al. — [OpenReview](https://openreview.net/forum?id=E6rncT8Glg) — *Atlanta Poster Session 4, **poster #A1310**: Thu 12/10, 4:30 PM–7:30 PM EST, Hall C1*  
  Generalizes JEPA-style latent world models using rewards from large video models.
- **Fast-WAM: Do World Action Models Need Test-time Future Imagination?** (Spotlight) — Yuan, Dong, Liu et al. — [OpenReview](https://openreview.net/forum?id=mBYJRAFq7D) — *Sydney Poster Session 3, **poster #S2509**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Do world action models need future imagination at test time, or only video modeling during training?
- **Learning POMDP World Models from Observations with Language-Model Priors** — Six, Panse, Fajeau et al. — [OpenReview](https://openreview.net/forum?id=2a3onHQUa2) — *Sydney Poster Session 2, **poster #S3113**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  An LLM proposes and refines POMDP world models from a few observation–action trajectories.
- **DRILL: Training World Models to Improve Policies, Not Predict Pixels** — Kang, Luo, Wei et al. — [OpenReview](https://openreview.net/forum?id=yy2Wa09ZfU) — *Sydney Poster Session 5, **poster #S2914**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Trains world models for the policy improvement they give, not for pixel accuracy.
- **EpicWorldModel: Exploration-driven Planning with Latent World Models** — Feng, Ost, Mei et al. — [OpenReview](https://openreview.net/forum?id=eX8xQG15Hs) — *Sydney Poster Session 1, **poster #S2410**: Tue 12/8, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Stochastic JEPA world models via flow matching, for partially observable tasks.
- **Hierarchical World Models with Implicit Dynamics** — Zhou, Wu, Cui et al. — [OpenReview](https://openreview.net/forum?id=53he7g9wCc) — *Sydney Poster Session 2, **poster #S204**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Hierarchical world model: high-level reachability plus a low-level inverse-dynamics model.

### VLA Models & Adaptation
- **Dodge-It: Learning Collision-Aware VLA Models for Robotic Manipulation** — Feng, Huang, Xu et al. — [OpenReview](https://openreview.net/forum?id=fbIwXVL9bQ) — *Sydney Poster Session 4, **poster #S2413**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Collision-aware VLA training that balances avoidance with task progress.
- **OASIS: Observation-Action Space Alignment via SE(3) Trajectory Prediction for Robotic Manipulation** (Spotlight) — Chen, Ren, Huang et al. — [OpenReview](https://openreview.net/forum?id=PGq5jFALJa) — *Sydney Poster Session 4, **poster #S2315**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Aligns intermediate representations with the action space through SE(3) trajectory prediction.
- **Beyond World-Frame Action Heads: Motion-Centric Action Frames for Vision-Language-Action Models** — Yang, Zhao, Yusong et al. — [OpenReview](https://openreview.net/forum?id=3qVJc7Gwrz) — *Sydney Poster Session 6, **poster #S2108**: Thu 12/10, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Motion-centric action frames and a prototype action head for VLAs.
- **NoTVLA: Semantics-Preserving Robot Adaptation via Narrative Action Interfaces** — Huang, Liu, Lin et al. — [OpenReview](https://openreview.net/forum?id=a0zV7TNKuT) — *Sydney Poster Session 5, **poster #S2405**: Thu 12/10, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Sparse narrative waypoints keep a VLA's semantic abilities through robot fine-tuning.

### Imitation Learning & Policy Execution
- **FASTER: Rethinking Real-Time Flow VLAs** — Lu, Liu, Fan et al. — [OpenReview](https://openreview.net/forum?id=1G2AcEojJU) — *Sydney Poster Session 2, **poster #S2400**: Tue 12/8, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Reaction time in action-chunking flow VLAs, and a sampling schedule that shortens it.

### Hierarchy, Skills & Language-Guided Agents
- **PO-PDDL: Learning Symbolic POMDPs from Visual Demonstrations for Robot Planning Under Uncertainty** — Tang, Xuanjin, Liu et al. — [OpenReview](https://openreview.net/forum?id=XYgtVaASQv) — *Sydney Poster Session 4, **poster #S2418**: Wed 12/9, 5:00 PM–8:00 PM AEDT, Hall 1–4*  
  Learns symbolic POMDPs (PDDL-style) from robot videos for planning under uncertainty.

### Dexterity, Humanoids & Embodiment
- **DexMirror: Real-to-Sim Scene Mirroring for Sim-to-Real Dexterous Manipulation** — Hua, Yuan, Chu et al. — [OpenReview](https://openreview.net/forum?id=MH1pV5BGQ8) — *Sydney Poster Session 3, **poster #S2403**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Real-to-sim-to-real with compositional Gaussian splatting for dexterous manipulation.
- **High-Dimensional Robotic Reinforcement Learning with Developing Synergies** — Shen, Kuniyoshi, Nakajima — [OpenReview](https://openreview.net/forum?id=bPifcfpxsk) — *Sydney Poster Session 3, **poster #S2505**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Learns low-dimensional actuator synergies online during RL for high-dimensional robots.

### Benchmarks, Datasets & Positions
- **ManiTaskGen: A Comprehensive Task Generator for Benchmarking and Improving Vision-Language Agents on Embodied Decision-Making** — Dai, Wang, Wan et al. — [OpenReview](https://openreview.net/forum?id=anDaczglpj) — *Sydney Poster Session 3, **poster #S2516**: Wed 12/9, 10:00 AM–1:00 PM AEDT, Hall 1–4*  
  Generates every feasible task in a scene, to benchmark and train embodied agents.
- **EmbodiedWorld-200K: Toward Embodied World Agents via Embodied-Planning Dataset and Interactive World Models** — Feng, Tang, lin et al. — [OpenReview](https://openreview.net/forum?id=uOO0f4pq0o) — *Paris Poster Session 5, **poster #P258**: Fri 12/11, 11:00 AM–1:00 PM CET, Palais des congrès Poster Hall*  
  Dataset and interactive world models for open-world embodied agents.
## Workshops

NeurIPS 2026 has 102 workshops across the three sites: Sydney on Dec 11–12, and Atlanta and Paris on Dec 12–13. These are the ones closest to robot learning, world models, adapting pretrained policies, and RL post-training. Times are start times, local to each site.

**Sydney (48 workshops):**
- **8th Robot Learning Workshop: Is Physical AI Going Zero-Shot?** — Sat Dec 12, 8:00 AM AEDT, Grand Ballroom B2–B3 — [workshop page](https://neurips.cc/virtual/2026/workshop/137521)
- **PTA: From Pretrained Representations to Acting Agents — Bridging Pretraining, Planning, and Test-Time Decision Making** — Sat Dec 12, 8:30 AM AEDT, Parkside 2 — [workshop page](https://neurips.cc/virtual/2026/workshop/137486)
- **Continual World Models** — Sat Dec 12, 8:00 AM AEDT, C4.4 — [workshop page](https://neurips.cc/virtual/2026/workshop/137499)
- **Continual Learning in the Era of Foundation Models and Embodied Agents** — Sat Dec 12, 8:30 AM AEDT, Hall 3 — [workshop page](https://neurips.cc/virtual/2026/workshop/137501)
- **Transitioning from Pre-training to Post-training** — Sat Dec 12, 8:00 AM AEDT, Cockle Bay Room 2 — [workshop page](https://neurips.cc/virtual/2026/workshop/137522)
- Already held on Friday, Dec 11: **Robot Learning with World Models: Capabilities, Frontiers, and Challenges** ([page](https://neurips.cc/virtual/2026/workshop/137517)), **World Models in Physical AI** ([page](https://neurips.cc/virtual/2026/workshop/137511)), and **Physical Understanding for Decision-Making: Bridging Foundation Models and Reliable Agents** ([page](https://neurips.cc/virtual/2026/workshop/137526)).

**Atlanta (26 workshops):**
- **Physical World Model** — Sun Dec 13, 8:00 AM EST, C202–C204 — [workshop page](https://neurips.cc/virtual/2026/workshop/137568)
- **Workshop on Towards Test-Time Continual Learning Agents** — Sun Dec 13, 8:00 AM EST, Hall C3 — [workshop page](https://neurips.cc/virtual/2026/workshop/137567)
- **Workshop on Evaluation of Interactive Agents** — Sun Dec 13, 8:00 AM EST, C208–C209 — [workshop page](https://neurips.cc/virtual/2026/workshop/137581)

**Paris (28 workshops, Palais des congrès):**
- **RoboPAD: Post-Training Adaptation of Robot Foundation Models** — Sat Dec 12, 8:30 AM CET, Room 343 — [workshop page](https://neurips.cc/virtual/2026/workshop/137618)
- **ELLIS Workshop on the Foundations of LLM Post-Training in Changing Environments** — Sat Dec 12, 8:30 AM CET, Room 251 — [workshop page](https://neurips.cc/virtual/2026/workshop/137615)
- **Reinforcement Learning for Experimental Sciences: Bridging the Simulation-to-Reality Gap** — Sat Dec 12, 8:30 AM CET, Room 341 — [workshop page](https://neurips.cc/virtual/2026/workshop/137621)

How the workshops connect to the papers:
- The Robot Learning Workshop, PTA, and RoboPAD go with the RL post-training and VLA sections above.
- Continual World Models, Physical World Model, and the Friday world-model workshops in Sydney go with the world model sections.
- Pre-training to Post-training and the ELLIS post-training workshop pair with the RLVR / GRPO vs PPO papers.
- (See the [full workshop list](https://neurips.cc/virtual/2026/events/workshop) for everything else on offer.)

## Themes Worth Following

A few threads run through this year's program:
- **RL post-training of VLAs and generative policies.** Most of the work keeps the stable supervised training and moves the improvement elsewhere: to test time (Test-Time Gradient Guidance of Flow Policies, FASTER), to offline goal-conditioned objectives (OGPO), or into world models (Reinforcing VLAs in Task-Agnostic World Models). Diffusion Guidance Is a Controllable Policy Improvement Operator gives a clean view of why guidance acts like policy improvement.
- **World action models.** Video backbones that predict the future along with actions: DiT4DiT and Masked Visual Actions. Fast-WAM asks whether the imagined future is needed at test time at all, and DRILL trains world models for the policy improvement they give rather than for pixel accuracy.
- **Action chunking meets RL.** ACPPO and SEAR make on- and off-policy RL work with action chunks, and FASTER: Rethinking Real-Time Flow VLAs looks at how chunking sets a robot's reaction time.
- **GRPO under the microscope.** Several papers look hard at the group-relative advantage that replaced PPO's critic: it is biased (Your Group-Relative Advantage Is Biased), symmetric in a way that hurts exploration (Unveiling Implicit Advantage Symmetry), and blind to prompts below a difficulty set by the group size (The Capability Frontier of GRPO). Your Language Model is Its Own Critic brings back a value baseline almost for free, and Is the Importance Ratio Necessary? finds that the trust region, not the importance ratio, keeps training stable.
- **Human video and latent actions.** METIS and Learning Human-Intention Priors pretrain dexterous VLAs on large egocentric human datasets, while FreeAct, LAFP, and RotVLA learn latent actions from video instead.

## How I Built This List

I ranked the papers with a model of my research interests, then grouped and summarized the top of the ranking.
- I started from all 9,274 accepted orals and posters, with their titles and abstracts.
- The model is trained only on my side: my publications and the papers I added to my library in the last six months. These are contrasted with a background of recent arXiv papers and the NeurIPS program itself, so each paper is compared with a typical NeurIPS paper. It combines an [arXiv Sanity](https://github.com/karpathy/arxiv-sanity-lite)-style linear SVM with [TPMS](https://www.cs.toronto.edu/~zemel/documents/tpms.pdf)-style affinity, the classic reviewer-matching score.
- The model's top 7% (649 papers) is the shortlist. The top 88 papers of the ranking became the list. The model under-ranks LLM post-training, since most of my reading is robotics, so I added 12 RLVR / GRPO vs PPO papers by hand. I then split the list into P0, P1, and P2, sorted it into topics, and drafted the one-line summaries with an LLM from the abstracts.

Every paper on the list links to its OpenReview page, which has the paper PDF. If you're at NeurIPS 2026 in Sydney, Atlanta, or Paris and this overlaps with your interests, I hope it saves you some filtering time. If it doesn't, the [CSV of every paper](https://github.com/milarobotlearningcourse/neurips2026-papers) is a good place to start your own list.

**Sources:**
- [NeurIPS 2026 program data](https://neurips.cc/static/virtual/data/neurips-2026-orals-posters.json): the official program, and the source of the titles, authors, OpenReview links, sites, poster sessions, and poster numbers.
- [Paper Copilot paper lists](https://github.com/papercopilot/paperlists): a community-maintained list with the abstracts of 6,437 main-track papers, matched to the program by OpenReview ID. The remaining abstracts come from each paper's NeurIPS page.
- [NeurIPS 2026 workshops](https://neurips.cc/virtual/2026/events/workshop): the workshop times and rooms at each site.

*A note on selection: this list is based on my own research interests, not on the quality of the work. There are great papers across all of NeurIPS 2026, and many excellent ones aren't here simply because they fall outside my group's areas.*

**The full list:** to be thorough, here is the whole shortlist the 100 were chosen from: the model's top 649 papers (643 unique; six are listed twice in the program), in ranked order with their poster details and abstracts, as [BibTeX](/assets/bib/NeurIPS_2026_full_list.bib) or [CSV](/assets/bib/NeurIPS_2026_full_list.csv).

{% comment %}
SOCIAL MEDIA DRAFTS (Liquid comment: stripped from the built page)
URL: https://www.fracturedplane.com/blog/2026/12/12/NeurIPS2026-Reading-List.html

--- twitter ---
NeurIPS 2026 has 9,274 papers across Sydney, Atlanta and Paris. I ranked them against my group's research from their abstracts and kept a prioritized reading list of 100 on RL post-training, world models, VLAs, and RLVR / GRPO vs PPO.

--- twitter reply ---
The list, with OpenReview links, poster sessions and numbers at all three sites, and the related workshops: {{URL}}
Every accepted paper with its abstract, as one CSV for making your own list: https://github.com/milarobotlearningcourse/neurips2026-papers

--- bluesky ---
I ranked the 9,274 NeurIPS 2026 papers against my group's research and kept a prioritized reading list of 100 on RL post-training, world models, VLAs, and RLVR / GRPO vs PPO. {{URL}}

--- linkedin ---
NeurIPS 2026 has 9,274 accepted papers across three sites: Sydney, Atlanta, and Paris. Nobody is reading all of them, so I ranked them against my group's research and kept 100. I'm sharing the list in case it's useful to others.

The ranking comes from a model of my research interests, trained on my publications and the papers I've read in the last six months, and applied to every paper's abstract. The result is grouped into must read, should read, and nice to read. Each entry has a one-line summary, an OpenReview link, and its poster details.

A few threads worth following this year:
• RL post-training of VLAs and generative policies
• World action models built on video backbones
• Action chunking meets RL
• GRPO under the microscope: biased advantages, group-size limits, and the return of the value baseline
• Human video and latent actions for VLA pretraining

The post also lists the related workshops at each site. To make your own list, every accepted paper with its abstract is in one CSV: https://github.com/milarobotlearningcourse/neurips2026-papers

{{URL}}

#NeurIPS2026 #RobotLearning #ReinforcementLearning #VLA #WorldModels
{% endcomment %}
