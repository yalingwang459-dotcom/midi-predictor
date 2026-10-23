# 语料修复与失败对照（不发布新模型）

## 实际发现

独立复现原v1/v2采样器，得到79407个样本，与原数据清单完全一致。
11516个窗口跨过源谱转换器标记的导航、拍号或速度边界；3499个窗口包含来自重叠音符连通片段的音。
两类有交集，不能相加。两类并集14321。另902个目标休止超过产品运行时最多2拍的范围。
完整证据见reports/single-note-corpus-audit.json。

“来自重叠片段”不代表那一个音本身一定错；问题是旧采样器会先产出和弦首音目标、跳过中间音、再把末音作为新旋律起点，破坏声部语义。
源谱导航边界不是人工标注的乐句边界，不能把修复此项说成已经学会断句。

## 已修复的准备流程

- 按时间重叠连通分量先整体分组，多音分量整个跳过，不选择和弦首音或最高音。
- 在转换器声明的导航边界、实际速度/拍号变化处重置上下文；跨边界持续音不强行截断来造样本。
- 休止超过产品支持的2拍时重置上下文；这仅是数据/产品范围一致，不是乐句标注。
- 默认仅取经过GM与顺序校验的第一小提琴声部，明确叫旋律候选，不冒充人工主旋律标注；可显式--staff all作其他实验。
- 修正量化：统一原点分别量化起点与终点，再算时长，避免分别四舍五入时人为出现一格重叠。

初步清洗后还检查出了量化问题，未采用那次初步权重；最终网格修复后的数据与实验另建目录，旧数据和已发布权重未修改。

## 最终固定对照

```sh
python scripts/audit-single-note-corpus.py --source training/data/cc0-source --out training/reports/single-note-corpus-audit.json
python -m training.single_note_training --source training/data/cc0-source --out training/data/single-note-clean-grid-v3 --staff violin1
python scripts/train-interval-note.py --data training/data/single-note-clean-grid-v3 --out training/runs/interval-note-clean-grid-v3 --epochs 12
python scripts/compare-clean-note-models.py --data training/data/single-note-clean-grid-v3 --candidate training/runs/interval-note-clean-grid-v3/best.pt --out training/reports/clean-note-comparison-v3.json
```

最终训练20144、验证1237、测试1256个样本，按原9/1/1作品划分不变。所有编码样本检查无量化后的相邻重叠。
训练仍只用真实语料，固定12轮、按验证NLL选权重，没有根据测试结果延长训练。
旧模型和清洗候选在同一批干净第一声部测试目标上分别28.66%与28.42%，没有改善。
两者在固定半音下降种子连续接回24个预测时仍100%小二度移动，且动机例子仍循环。
不是新独立测试作品；清洗、声部选择和数据量同时变化，不能据此隔离某一因素的因果效果。

## 结论与部署

这些数据缺陷必须修，但清洗与再训没有解决自由连续生成问题。
已证明当前局部单步目标+逐项最高分的使用方式仍可稳定陷入循环；不能继续以单步命中率替代音乐性验收。
下一版设计需先明确拍位、调性/和声条件、乐句位置等真实训练标注，以及连续补全的对照验收；不是继续加随机性或强行禁用某个音程。
本轮不导出新部署权重、不修改training/weights中已发布文件、不发安装包，不要求用户再次下载。
