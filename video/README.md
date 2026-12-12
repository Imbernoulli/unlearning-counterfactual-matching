# CS 289A 项目视频：Machine Unlearning by Matching Held-Out Behavior

课程规定视频里的声音必须是组员本人，所以这里只做好了画面（10 页动画幻灯片）、英文旁白稿和录音合成工具。录好音、跑一条命令，就能得到最终视频。

## 文件

| 文件 | 用途 |
|------|------|
| `video_silent.mp4` | 无声版成片：1920×1080，2:38，按每分钟 150 词的语速排好时间 |
| `video_silent.srt` | 对应的英文字幕（可选，上传时附上） |
| `script.md` | **旁白稿**：每页英文台词、页面内容、建议分工、发音提示、每个数字在 main.tex 里的出处 |
| `slides.html` | 动画源文件。用 Chrome 或 Edge 打开即可预览，下方会显示台词（空格暂停，← → 翻页） |
| `recorder.html` | **录音页**：每页一段，显示台词和缩略图，并实时估算总时长 |
| `render.py` | 合成脚本：按你们每段录音的实际长度重新排动画，再混音、导出 |
| `content.js` | 旁白文本（唯一来源，改台词改这里） |
| `prep_data.py` → `data.js` | 从论文数据目录（课程仓库的 `data/`，用 `--data` 指定）生成图表用的数字；`data.js` 已生成好，不需要重跑 |
| `preview/` | 每页的静态截图 |
| `models/sh.rnnn` | RNNoise 降噪模型（见 `models/README.md`） |

## 步骤

1. **预览**：双击 `slides.html`，或直接看 `video_silent.mp4`。
2. **录音**（推荐用录音页）：用 Chrome 或 Edge 打开 `recorder.html`，允许麦克风。
   每页按空格开始、再按空格停止，可回放、可重录，然后点 “Save all recorded”。
   文件会以 `slide01.webm` … `slide10.webm` 存进浏览器的下载文件夹。
   把它们移到本目录下的 `recordings/` 里。三个人可以各录各的页，放进同一个文件夹即可。
   - 用别的软件录（手机、Audacity、Windows 录音机）也可以，只要命名为 `slide01.m4a` … `slide10.m4a`（wav、mp3、m4a、webm 都支持）。
3. **合成**（Linux 或 WSL）：
   ```bash
   cd video
   python3 render.py --audio-dir recordings
   ```
   脚本会先给每段录音去底噪（80 Hz 高通 + RNNoise 语音降噪 + 只作用于停顿处的轻度噪声门），
   再裁掉开头结尾的空白和按键声，把每段统一到 −16 LUFS，让每页的时长跟着录音走，
   最后输出 `video_final.mp4` 和 `video_final.srt`。处理后的单段音频在 `recordings/cleaned/`，方便试听。
   不想降噪就加 `--no-denoise`。
   **总长超过 2:58 时会拒绝导出**（课程规定超过 3:00 不评分）。这时把最长的几页说快一点重录即可。
   - 另一种做法：边播放 `video_silent.mp4` 边录一整条音轨，然后运行 `python3 render.py --voice voice.m4a`。
4. **提交**：上传视频，把链接填进报告 `main.tex` 里的 `[VIDEO LINK TO BE ADDED]`，
   并按那里的 TODO 注释，给 cs189-instructors@berkeley.edu 开查看权限。

## 内容（10 页，约 2:38）

动机 → 关键观察（Retrain 把被删图片当成没见过的图片：仍然约 95% 正确，只是置信度更低）→
方法（log-odds 置信度、类内分位数匹配、offset 和 curve 校准、10 个 epoch 微调并每 9 步插入一个 forget batch、学习率衰减）→
评估（UA、RA、TA、MIA 四个指标；AvgGap；12 次冻结测试）→
结果（0.34 对比 SalUn 的 1.23，12 次全胜，噪声下限 0.18；在新划分上常数 offset 与 curve 效果相当）→
局限（错误数相近，但只有 76 张是同一批图片；MIA 偏弱）→ 总结。

图表都用论文的真实数据绘制（课程仓库 `data/` 里的 `*.csv`、`*.json`，以及 main.tex 的 Table 3 和 Table 7）。
只有第 4 页的分位数匹配是示意图，页面上标了 “schematic”。

## 环境

- `pip install playwright imageio-ffmpeg`，再运行 `playwright install chromium`。
- 如果 Chromium 因为缺少 nss、nspr 或 alsa 这些系统库而无法启动，又没有 sudo，可以用 conda 补齐：
  `conda create -p ~/miniforge3/envs/cs289video -c conda-forge nss nspr alsa-lib`，`render.py` 会自动使用这个环境。
- 字体都是 SIL Open Font License（见 `fonts/README.md`）。
- `recordings/` 和 `video_final.*` 已写进 `.gitignore`，录音默认不会被提交。
- 改了台词（`content.js`）或画面（`slides.html`）之后重新运行 `render.py` 即可。动画的出现时机绑定在台词里的短语上，改词时注意保留 `slides.html` 里 `A.cue('...')` 引用的短语。
