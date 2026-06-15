# CVPR 2026：DAAAM - Describe Anything, Anywhere, at Any Moment

[[arXiv](https://arxiv.org/abs/2512.00565)] [[项目主页](https://nicolasgorlo.com/DAAAM_25)]

<p align="center">
  <img src="assets/Title_Figure_compressed.drawio.png" alt="DAAAM Overview"/>
</p>

以基础模型优先的实时机器人建图：SAM 分割、BotSort 跟踪和 VLM grounding 输入到 [Hydra](https://github.com/MIT-SPARK/Hydra)，并在线构建 3D 动态场景图。

主要贡献：
- 面向局部化图像描述模型的、基于优化的新型语义描述前端
- 具备实时性能的分层 4D 场景图构建
- 在 NaVQA 和 SG3D 基准上取得当前最先进结果

ROS 2 接口位于 [DAAAM-ROS](https://github.com/MIT-SPARK/DAAAM-ROS)。

**[安装](INSTALL.zh-CN.md) | [运行](RUNNING.zh-CN.md) | [代码库](CODEBASE.md) | [DAAAM-ROS](https://github.com/MIT-SPARK/DAAAM-ROS)**

## 论文

如果你在工作中使用了这份代码，请引用以下论文：

Nicolas Gorlo、Lukas Schmid 和 Luca Carlone, "**Describe Anything, Anywhere, at Any Moment**"。*arXiv preprint arXiv:2512.00565*, 2025.

```bibtex
@article{Gorlo2025DAAAM,
      title={Describe Anything Anywhere At Any Moment},
      author={Nicolas Gorlo and Lukas Schmid and Luca Carlone},
      year={2025},
      eprint={2512.00565},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2512.00565}
}
```

> 本工作受到 ARL DCIST 项目和 ONR RAPID 项目的支持。
