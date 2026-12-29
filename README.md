# P4 · 弱信号与因子组合

删除单独表现弱的信号，会损失多少联合预测能力？

**2026-12-29 · 合成面板**　在高相关、稠密弱信号模拟中，Ridge 与 Lasso 的误差差异区间跨零。校正重复列后 Ridge 预测保持不变。

[首轮结果与复现命令](RESULTS.md) · [跨组审查](https://github.com/mengmeng12/alpha-research-inputs/blob/main/REVIEW.md)

[研究计划](PLAN.md) · [输入契约](https://github.com/mengmeng12/alpha-research-inputs/blob/main/CONTRACT.md) · [研究协议](https://github.com/mengmeng12/alpha-research-inputs/blob/main/PROTOCOL.md) · [六组进度](https://github.com/mengmeng12/alpha-research-inputs)


## 本地复核

本轮使用 Python 3.13.5，依赖版本见 [requirements.txt](requirements.txt)。脚本生成模拟面板，无需课程数据。

```sh
python -B -m unittest discover -v
```
