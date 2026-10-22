# 专项单音符训练（不自动替换桌面模型）

只使用锁定 OpenScore/StringQuartets commit 9be3df2ace482130fe031b9e8a647cdf112ed243 的 CC0 乐谱。
这是古典弦乐四重奏的独立声部，不代表流行/R&B、作曲建议或审美认证。

```sh
python -m training.openscore fetch --out training/data/cc0-source --limit 12 --budget-mb 10
python -m training.openscore convert --source training/data/cc0-source
python -m training.single_note_training --source training/data/cc0-source --out training/data/single-note-v1
python scripts/train-single-note.py --data training/data/single-note-v1 --out training/runs/single-note-v1 --steps 600
```

需要 training/requirements.txt 内的 music21 与 PyTorch 依赖。CPU首轮基线：128维、3层、4注意力头，上下文最多16音，batch32。
每个目标仅一个真实音符的5个事件token及结束符；交叉熵反向传播。不是整段生成再取第一个。
训练从随机权重开始，但随机初始权重永不用于桌面推理。原SkyTNT权重及用户工程不变。
同一作品的所有声部按work_id分到同一集合；另外校验完整音乐指纹，防止重复内容跨集合。
多音/重叠处断开单旋律片段，不从和弦强行取最高音当旋律。
最多16个前文音符，固定中性速度/拍号元数据；当前模型不学习风格标签及真实拍位条件。

## 验收

训练结束后载入验证损失最小的权重，在独立测试作品中均匀取256个目标。
自由预测起始位置、音高、时长、力度，不将真实目标时间作为音高预测条件。
报告音高准确率、重复上音基线、预测重复率、起始时间误差、已加载模型推理中位数/P95。
测试仅一部作品，统计代表性有限。训练损失下降不等于听感改善，不能仅依据ready_for_evaluation字段发布。
若不优于重复上音基线，明确记录失败，不自动部署到桌面。
无论结果如何，M1 Air 8GB、HTTP/GUI完整端到端<500ms及AI内存<=1GB都须实机另验。

## 首轮实际结果

11部可用作品（9训练/1验证/1测试），1部因源谱标注冲突跳过。
71020训练、4327验证、4060测试样本，参数953984，600步，初始验证损失7.8697降至1.1697。
测试取256例：自由预测音高11.328%，重复上音基线18.359%，未达标。
CPU4线程已加载模型推理中位数约4.49ms，P95约5.28ms；不是Mac端到端结果。
模型权重仅保留在training/runs/single-note-v1，不发布到桌面或宣传为改善。
报告见reports/single-note-v1.json。测试集已被本轮查看，不应反复据此调参；后续模型选择用验证集，最终扩大独立作品测试。
