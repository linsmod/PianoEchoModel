# PianoSoundLLM


 - 声学模型（acoustic）用于固化VST的声学特性，需要MIDI数据集配合
 - 主模型（bridge）使用固化的声学模型，用于复述或续写。 模型的输入是MIDI+该MIDI经上述VST渲染后的音频（其一或Both）。
 - 主模型依赖声学模型，如果声学模型的数据集变化，需要顺次训练，一般不依赖旧声学模型。
 - 允许存在多个配对的声学模型+主模型，训练时给tags区分。runs/acoustic/<tag> runs/bridge/<tag>
 - 本项目与FreePiano 无关，只是放在该目录下

### 模型迁移 - Warm Start
如果只更改了日志或history格式（通常要求模型格式兼容）
举例：
从 music_a1/last.pt warm start 得到 music_a2
cd "h:\迅雷下载\freepiano-code-7ddaaff5a0712b811f24b7bc42f07abeefcb659c\freepiano-code-7ddaaff5a0712b811f24b7bc42f07abeefcb659c\py-asio-sse" && Start-Process -FilePath "H:\Python\Python310\python.exe" -ArgumentList "train_acoustic.py","--pack","F:\packs\music_composed.pack","--cache","dataset/music_composed/cache","--root","dataset/music_composed","--tag","music_a2","--init","runs/acoustic/music_a1/last.pt","--epochs","20","--ft_lr","0.0002","--batch","8","--window","512","--d","256","--layers","4","--vel_mode","last_onset","--seed","1234","--workers","0" -WorkingDirectory "h:\迅雷下载\freepiano-code-7ddaaff5a0712b811f24b7bc42f07abeefcb659c\freepiano-code-7ddaaff5a0712b811f24b7bc42f07abeefcb659c\py-asio-sse" -WindowStyle Hidden; Start-Sleep -Seconds 180; Get-Content runs/acoustic/music_a2/train.log | Select-Object -Last 6


## 已完成
一阶段，采样框架基础，
界面：server.py + static/piano.html

二阶段 训练 PianoSoundLLM
训练数据集：MIDI -> 数据量少时用脚本衍生 -> vst渲染 -> 训练数据（PACK格式）

## 环境
torch：pytorch.bat

## 默认VST
Pianoteq 6

## Machine
注意gpu设备规格，本机CPU/MEM/GPU是共享的，你不一定能获得最大容量，合理规划用量用时，减少低效用法，允许空闲时全量占用，但避免长时间满量占用。
训练轮数多时，建议二分或三分。决定用就放心用，如果可以，铺满~80%吞吐只给系统留点余量就行，不要拉起进程又不放量纯浪费时间。


## 一个包含模型定位和数据要求的讨论
[text](<diray/2026-10-23 QA1.md>)




