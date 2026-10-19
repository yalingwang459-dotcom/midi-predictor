# 0.3真实多乐器输出样例

原旋律为开发时自行写入的16个C大调音符，不是训练集参考目标。
固定SkyTNT多轨权重、seed=43，生成两小节吉他/低音/弦乐/鼓，原旋律逐项保持不变。
`multitrack-model-example.mid`含5条GM乐器轨；同名JSON可在Midi Studio打开。
同名WAV使用当前原生引擎的实际采样和合成鼓离线渲染，未额外修改音色或响度；它用于试听，不代表新增了GUI音频导出功能。
`multitrack-validation.json`记录实际CPU服务结果、模型hash和耗时；不是M4性能或听感评分。
模型权重与第三方源码为官方声明的Apache-2.0；源码许可及来源见training/vendor/skytnt。
样例不含下载的训练MIDI。音源署名与许可见public/soundfonts/ATTRIBUTION.md。
