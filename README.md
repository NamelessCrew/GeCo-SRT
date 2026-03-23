# GeCo-SRT: Geometry-aware Continual Adaptation for Cross-Task Sim-to-Real Transfer

[**CVPR 2026**](https://cvpr.thecvf.com/) | [**Paper**](https://arxiv.org/abs/2602.20871)

> **Geometry-aware Continual Adaptation for Cross-Task Sim-to-Real Transfer**

This repository contains the official implementation of **GeCo-SRT**, a geometry-aware continual adaptation framework for cross-task sim-to-real transfer in robotic manipulation.

## 🔔 Coming Soon

This repository is currently under preparation.

**Stay tuned!** The complete codebase will be released soon.

## 📝 Abstract

Bridging the sim-to-real gap is important for applying low-cost simulation data to real-world robotic systems. However, previous methods are severely limited by treating each transfer as an isolated endeavor, demanding repeated, costly tuning and wasting prior transfer experience. To move beyond isolated sim-to-real, we build a continual cross-task sim-to-real transfer paradigm centered on knowledge accumulation across iterative transfers, thereby enabling effective and efficient adaptation to novel tasks. Thus, we propose GeCo-SRT, a geometry-aware continual adaptation method. It utilizes domain-invariant and task-invariant knowledge from local geometric features as a transferable foundation to accelerate adaptation during subsequent sim-to-real transfers. This method starts with a geometry-aware mixture-of-experts module, which dynamically activates experts to specialize in distinct geometric knowledge to bridge observation sim-to-real gap. Further, the geometry-expert-guided prioritized experience replay module preferentially samples from underutilized experts, refreshing specialized knowledge to combat forgetting and maintain robust cross-task performance. Leveraging knowledge accumulated during iterative transfer, GeCo-SRT method not only achieves 52% average performance improvement over the baseline, but also demonstrates significant data efficiency for new task adaptation with only 1/6 data. We hope this work inspires approaches for efficient, low-cost cross-task sim-to-real transfer.


## 🏗️ Project Structure (Planned)

```
GeCo-SRT/
├── configs/          # Configuration files for experiments
├── geco_srt/         # Core implementation
│   ├── models/       # Neural network architectures
│   ├── adaptation/   # Adaptation strategies
│   └── utils/        # Utility functions
├── scripts/          # Training and evaluation scripts
├── data/             # Data loading and processing
├── notebooks/        # Visualization and analysis
└── docs/             # Documentation
```

## 🚀 Quick Start (Coming Soon)


*Detailed results coming soon*

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@misc{yu2026gecosrtgeometryawarecontinualadaptation,
      title={GeCo-SRT: Geometry-aware Continual Adaptation for Robotic Cross-Task Sim-to-Real Transfer}, 
      author={Wenbo Yu and Wenke Xia and Weitao Zhang and Di Hu},
      year={2026},
      eprint={2602.20871},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2602.20871}, 
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

For questions and feedback, please open an issue or contact universalmariner@bjfu.edu.cn.

---

**Note**: This is a research project and the code is provided for academic purposes.
