# 单音符预测质量实验 v2

此实验不更新DAW、不发安装包、不修改原SkyTNT/Aria权重或用户工程。
目标是检查模型能否比重复音和线性延续更好地预测真实旋律下一音，而非给最高概率候选加审美解释。

## 方法

以真实前文音符的音高、相邻音程、时长、休止和力度作为输入，最多16音。
44.1万参数、两层GRU，一次前向输出下一音程、休止、时长、力度的分类分布。
没有同音降权、方向反转规则、随机挑音或音阶过滤。音高只限制在MIDI合法范围。
与v1相比同时更换表示、模型和训练预算；不能把提升全部归因于某一项改变。

沿用明确CC0、固定版本OpenScore弦乐四重奏语料，9作品训练、1验证、1原测试。
固定12轮，总6660步；仅按验证音高负对数似然选择，最佳为第4轮/2220步；继续训练出现验证恶化，未以更久训练冒充更好模型。
预处理、词表与work_id划分沿用single-note-v1。测试文件不会作为模型输入的标签条件。

```sh
python scripts/train-interval-note.py --data training/data/single-note-v1 --out training/runs/interval-note-v2 --epochs 12
```

权重保留在training/runs/interval-note-v2/best.pt（约1.7MB），仅研究候选，不自动加载。

## 额外作品检查

原v1测试作品已被查看，不能称为新独立基准。因此从同一锁定仓库额外下载/转换到24份谱，检查未出现在旧训练/验证/测试清单的10部可用作品。
3份源谱因拍号/速度冲突或不连续连音线被转换器拒绝；未伪造补齐。
额外作品没有参与权重训练、轮次选择或候选提示调参。校验原MIDI哈希和旧/新精确音乐指纹。

```sh
python -m training.openscore fetch --out training/data/cc0-extra --limit 24 --budget-mb 20
python -m training.openscore convert --source training/data/cc0-extra
python scripts/evaluate-interval-note-external.py --checkpoint training/runs/interval-note-v2/best.pt --training-manifest training/data/single-note-v1/manifest.json --source training/data/cc0-extra --out training/runs/interval-note-v2/external-evaluation.json
```

10部额外作品、68337目标（同作品中的相邻样本有关联，不是68337次独立实验）：

| 方法/子集 | 原谱下一个音高命中率 |
| --- | --- |
| 新模型，总体 | 30.61% |
| 重复上一音，总体 | 17.03% |
| 延续上一音程，总体 | 15.82% |
| 新模型，原谱转折处 | 24.42% |
| 新模型，原谱跳进≥5半音处 | 6.57% |

定义：转折为目标音程与上一音程异号；重复/同方向/跳进是原谱事件的分组，不是给模型的输入条件。
方向命中率另见报告；总体51.34%，转折处56.01%。高于两条机械基线不等于像人作曲或听感优秀。
报告：reports/interval-note-v2.json、reports/interval-note-v2-external.json。

## 演示性输入（非训练材料）

下降音列[79,77,75,73,71,69,68,66,64,63]：首选64，次选61，模型能给出转向候选，未强制转向。
两个G5：[79,79]仍可能首选79（26.3%），说明学习并没有保证不重复。不能把展示一例当作质量认证。

## 性能与边界

Linux CPU4线程，已加载模型单样本前向中位约0.80ms、P95约0.96ms。
不包含JSON/HTTP/GUI/编码和屏幕显示，不代表M1/8GB完整端到端达标。
当前报告主要评估音高，休止/时长/力度头尚未完成独立产品验收。
没有乐句边界标注、人类喜好训练、长段结构监督，也没有流行/R&B语料验证。
因此保留为研究候选，不自动替换桌面模型，不要求用户下载。
