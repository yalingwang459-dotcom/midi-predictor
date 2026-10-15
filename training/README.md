# 实验性音乐语料训练

本目录真正训练 MIDI 事件模型的权重，不是让 Qwen 按提示词拼音符。
**尚未替换音乐网页中的 Ollama 生成器；完成训练也不等于音乐质量达标。**

## Mac 使用

安装 Python 3.11–3.13 后，双击项目根目录的 **训练音乐模型.command**。
不需要关闭音乐网页的终端，也不依赖 Ollama。首次需联网安装 Python 包；
M4 上选择 PyTorch MPS，若不可用则显示 CPU。尚未在用户的 M4 实机测量速度和内存。
训练耗时取决于设备与可用窗口数量，不承诺实时训练或实时逐音符预测。
Control+C 可保存当前可恢复检查点；再次双击继续。恢复保留权重和优化器，
不保证相同的数据顺序或逐步完全一致。训练中断时当前 epoch 可能重复。

入口顺序：固定版本下载12首作品 → MusicXML转四轨MIDI并过滤 → 按作品划分数据 →
三个epoch的训练和验证 → 在保留的测试作品上计算指标。
默认小模型192维、4层、4个注意力头、1536事件token上下文，batch size 1。
这只是小语料基线：两小节窗口无法学习整首曲式。

## 语料与许可

当前选择 [OpenScore String Quartets](https://github.com/OpenScore/StringQuartets)，
固定提交 `9be3df2ace482130fe031b9e8a647cdf112ed243`。
[作者的说明](https://github.com/OpenScore/StringQuartets/blob/9be3df2ace482130fe031b9e8a647cdf112ed243/README.md#license-and-acknowledgement)
明确把乐谱以 [CC0](https://github.com/OpenScore/StringQuartets/blob/9be3df2ace482130fe031b9e8a647cdf112ed243/LICENSE.txt) 发布。
下载同时保留许可、作者索引、原始链接、提交号和每个文件SHA256。
校验和用于检测本地改变，不冒充作者提供的独立校验值。

不是下载整个仓库。`fetch` 按作品路径哈希选择12首不同四重奏，每首取一个源谱；
实际压缩MusicXML合计约2.1MB，默认总上限20MB。
不下载音频、PDF、MuseScore安装包或104.3GB的Slakh包。
Python/PyTorch依赖和检查点会额外占用空间。

第一、第二小提琴、中提琴、大提琴保留独立轨道与GM乐器40/40/41/42。
任务中暂将四个谱表映射为旋律、副声部、伴奏、低音；这不表示第一小提琴
在所有段落都是主旋律。不补不存在的鼓轨，不把大提琴改标成电贝斯。
风格范围是西方古典弦乐四重奏，不提供国风、爵士、电子等未训练风格的保证。
`style_labels`只是语料范围说明，不是可切换风格的模型输入或风格识别结果。
[OpenScore Lieder](https://github.com/OpenScore/Lieder)（同为CC0）是后续候选，当前未接入训练。

## 数据处理和验证边界

- music21 9.7.1读取MusicXML语义和力度，声部感知的PPQ导出器合并连音线。
  训练使用原谱记谱顺序，不展开反复；排除跨反复、反复房子及乐章边界的窗口。
  因此中间MIDI用于局部训练片段，不是完整演奏的复原。解析/转换失败明确记录并跳过。
- MIDI保留PPQ节拍、音高、GM程序、力度和时值。变拍号处重新对齐小节网格；跳过跨实际变速的窗口、未结束的音符、非四重奏乐器顺序，以及超长样本。
  MIDI导出后默认无额外起始延迟。
- 24 ticks/四分音符，保留三连音网格；力度量化16级。微时值和演奏细节会损失，
  乐谱语料也不等同于真人演奏。这一轮学习声部关系，不是训练专业音源。
  同音高重叠会规范化：去掉被完全覆盖的事件，并裁去后音重叠起始段，可能损失细节；
  本次源谱检查计数见[验证记录](VALIDATION.md)。
- 同一作品路径下的所有乐章保持在同一划分。完全相同内容在划分前去重；
  近似重复、改编和转调版尚未自动识别。至少10首可用独立作品才写训练集。
- 任务一：给定第一小提琴，预测其余声部。任务二：给定前半窗口，续写后半窗口。
  附加只有旋律历史的续写样本。仅在目标事件上计算交叉熵，保留原旋律条件。
- 使用因果注意力，支持KV缓存。验证集选最佳检查点，测试集仅在训练结束后报告。
  损失和token准确率是给定真实历史目标的下一token评估，不能代替模型自由生成试听。
  `token_accuracy` / `perplexity`不是好听程度，也不是校准后的音符概率。
- 12首只用来跑通和建立基线；模型可能过拟合。必须扩充训练语料并对未见作品试听、
  比较原生成器与训练模型，才能判断训练有没有改善音乐性。

## 文件和命令

全部原始语料、划分、检查点和Python环境都已加入gitignore，不上传到仓库。

```bash
python3 -m venv .venv-music
.venv-music/bin/python -m pip install -r training/requirements.txt
.venv-music/bin/python -m training.openscore fetch --out training/data/openscore-starter
.venv-music/bin/python -m training.openscore convert --source training/data/openscore-starter
.venv-music/bin/python -m training.openscore prepare --source training/data/openscore-starter --out training/data/openscore-prepared
.venv-music/bin/python -m training.train --data training/data/openscore-prepared --out training/runs/openscore-starter --preset starter
```

Linux仅CPU验证时可先从PyTorch官方CPU索引安装 `torch==2.9.1`，然后安装requirements。
Cloud测试不表示MPS已验证。

输出：

- `training/data/openscore-starter/sources.json`：来源、许可、下载校验。
- `converted.json`：转换成功项、明确跳过的失败项、MIDI校验。
- `training/data/openscore-prepared/manifest.json`：整首划分、窗口数量、过滤理由。
- `training/runs/openscore-starter/status.json`：阶段、步数、设备、损失与测试指标。
- `best.pt` / `last.pt`：最佳验证权重 / 可恢复的权重与优化器。

`ready_for_evaluation`仅在非合成测试、训练步数大于0且验证损失比初始值下降时成立。
它不表示音乐质量已验证，也不会激活网页模型。合成测试权重始终不具备该状态。
读取检查点使用PyTorch的`weights_only=True`，不要加载来路不明的模型文件。

## 流程测试

```bash
OMP_NUM_THREADS=2 .venv-music/bin/python -m unittest discover -s training/tests -v
```

测试中的人工MIDI只检查工程正确性：四轨往返、三连音/和弦事件、目标掩码、
作品划分和篡改/泄漏拒绝、真实反向传播、因果性与KV缓存一致性。
测试样本和随机初始化权重不能作为训练音乐的结果展示。

旧的Slakh准备器保留为可选工具 `python -m training.prepare`。
它需要用户已有的本地Slakh MIDI/metadata，当前不提供Slakh自动下载。
Slakh的CC BY数据许可不等于替所有底层歌曲提供了商业版权授权。

## 未见作品试听（独立于网页）

训练完成且验证损失优于随机初始化后，可导出同一测试条件下的模型结果与原谱参考：

```bash
.venv-music/bin/python -m training.predict --checkpoint training/runs/openscore-starter/best.pt --data training/data/openscore-prepared --out training/runs/audition-01
```

生成`model.mid`、`reference.mid`和报告，可分别导入DAW试听。
模型读取的是相同的输入条件，不读取被留出的参考目标音符；参考曲不会当作模型输出。
只用语法约束确保音乐token类型、轨道和时间合法；音高、时值来自模型logits，
没有固定和弦音符回退。若模型未在上下文内结束，会明确失败，不导出被截断的假成品。
这也可能发生在尚未充分训练的检查点上。训练用的合成流程测试权重拒绝加载。

双击入口会在完整训练后自动生成6个未见样本诊断，保存于运行目录的
`audition-步数`子目录。`*-model.mid`是模型预测，`*-reference.mid`是原谱参考。
报告中的`complete_multitrack`只表示目标声部均出现；漏声部会明确记录。
即使覆盖通过也不代表完整乐曲、目标风格或听感合格。
