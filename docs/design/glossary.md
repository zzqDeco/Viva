# Viva UI Term Glossary (EN ↔ 中文)

> Canonical creator-facing terminology for all Viva UI copy (`crates/viva-app/locales/*.yml`).
> Audited from existing strings across `crates/viva-app/src/*.rs`.
> **Rule:** Write for content creators who know basic editing — never expose ML/DSP/internal jargon directly in primary labels.

## 1. Core Editing Concepts

| English (`en`) | 中文 (`zh-CN`) | Avoid / Notes |
|---|---|---|
| Project | 项目 | Prefer over 工程 in creator-facing UI |
| Sequence | 序列 | Use for timeline aspect/FPS variants (`9:16`, `16:9`) |
| Asset / Media | 素材 | Use "Media" for import buttons ("Import media…") |
| Media library | 素材库 | Replaces old `Media Map` / `素材图谱` in user copy |
| Clip | 片段 | Consistent across timeline, inspector, and chat |
| Track | 轨道 | Video track = 视频轨, Audio track = 音频轨, Text track = 字幕轨 |
| Main track | 主轨道 | Avoid `主画面轨 V1` unless showing the track badge `V1` |
| Close track gaps | 消除主轨空隙 | Avoid bare `Magnetic` / `主轨磁吸`; say what the action does |
| Snap | 吸附对齐 | Drag alignment toggle; avoid repeating `Magnetic` / `磁吸` |
| Clip preview | 素材预览 | Replaces broadcast jargon `Source Monitor` / `源监视器` |
| Settings… | 设置… | Native `⌘,` preferences modal + `Viva` menu; keep appearance & language out of `⌘K` |
| Timeline | 时间线 | Bottom canvas mode 1 |
| Transcript | 文字稿 | Bottom canvas mode 2 (replaces `口播粗剪` tab label) |
| Playhead | 播放头 | |
| Marker | 标记 | Chapter marker = 章节标记 |
| Revision | 版本 | Replaces `快照` / `Git PACK` in UI copy |
| Restore to before | 还原至此修改前 | Primary action on Agent ChangeCard |
| Safe zones | 安全区参考线 | |
| Inspector | 检查器 | Replaces `片段检查器` in slim panel headers |
| Drawer | 抽屉 / 侧栏 | Left rail drawers: Assets / Effects / AI |

## 2. Editing Actions

| English (`en`) | 中文 (`zh-CN`) | Avoid / Notes |
|---|---|---|
| Import media… | 导入素材… | Drop `本地` when context is clear |
| Export MP4 | 导出 MP4 | Put hardware acceleration note in tooltip/subtitle |
| Split | 分割 | Shortcut badge via `Kbd` |
| Ripple delete | 波纹删除 | Plain "Delete" / "删除" when gaps are closed automatically |
| Trim (In / Out) | 裁切（入点 / 出点） | |
| Nudge | 微调 | |
| Undo / Redo | 撤销 / 重做 | |
| Mute / Unmute | 静音 / 取消静音 | |
| Hide / Show | 隐藏 / 显示 | Track visibility |
| Lock / Unlock | 锁定 / 解锁 | Track lock |
| Add to track | 添加到轨道 | Replaces `+ 上轨` |
| Apply effect | 应用特效 | Replaces `+ 挂载` |
| Remove effect | 移除特效 | |
| Enable / Disable | 启用 / 禁用 | |
| Reset to default | 重置为默认 | Inspector scrub slider reset |
| Remove phrase | 剔除此句 | Transcript sentence cut |
| Remove word | 删除此词 | Transcript word cut |
| Cut tool (B) | 切割 (B) | Avoid literal `Blade` / `剃刀` |
| Check video & audio issues | 检测画面与音量问题 | Replaces vague `Review` / `检查成片` for automated QA checks |
| Get pacing suggestions | 获取节奏优化建议 | Replaces `Review video` for AI creative feedback prompts |
| Add marker | 添加标记 | |
| Zoom in / Zoom out | 放大 / 缩小 | |
| Play / Pause | 播放 / 暂停 | |
| Frame back / Frame forward | 上一帧 / 下一帧 | Replaces `-1帧` / `+1帧` |

## 3. Effects, Color & Audio

| English (`en`) | 中文 (`zh-CN`) | Avoid / Notes |
|---|---|---|
| Effect | 特效 | Use singular/plural consistently |
| Transition | 转场 | |
| Color & LUT | 调色 / LUT | Replaces `调色/Log` where non-Log presets appear |
| Blur & Glow | 模糊与发光 | |
| Chroma key / Cutout | 抠像 / 遮罩 | |
| Particle & 3D | 粒子与 3D | |
| Audio effects | 音频处理 | Replaces `音频DSP` |
| Volume | 音量 | |
| Speed | 变速 | |
| Audio ducking | 自动压低背景音 | Explain briefly instead of bare `Ducking` |
| Loudness | 响度 | Keep `LUFS` only inside detailed meter readouts |
| True peak | 真峰值 | Keep `dBFS` only inside detailed meter readouts |
| Clipping | 削波 | |
| Brightness / Luminance | 亮度 | |
| Black frame / Freeze frame / Flicker | 黑帧 / 冻结帧 / 频闪 | Video review checks |

## 4. AI Capabilities (Creator-Friendly Names)

**Rule:** Never expose `VAD`, `ASR`, `VLM`, `TTS`, `ANE`, `NPU`, `ONNX`, `MLX`, or raw model IDs in primary card titles. Keep technical model IDs only inside secondary metadata / tooltips.

| Internal / Old Label | Preferred `en` | Preferred `zh-CN` |
|---|---|---|
| `Transcribe` / `语音转写 (ASR)` | Transcribe speech | 语音转文字 |
| `ForcedAlign` / `逐词强制对齐` | Sync words to audio | 逐词时间对齐 |
| `VoiceActivity` / `语音活动检测 (VAD)` | Remove silences | 智能去停顿 / 静音检测 |
| `Diarize` / `说话人分离` | Identify speakers | 区分说话人 |
| `Tts` / `神经语音合成 (TTS)` | Text to speech | 文字转语音 |
| `VoiceClone` / `音色克隆` | Voice cloning | 声音克隆 |
| `SoundEvents` / `声音事件识别` | Detect sound events | 识别环境音 |
| `MusicGenre` / `音乐曲风标签` | Tag music style | 识别音乐风格 |
| `BeatTrack` / `音乐节拍卡点` | Detect beats | 音乐节拍卡点 |
| `Denoise` / `人声降噪隔离` | Clean up voice | 人声降噪 |
| `SeparateStems` / `人声伴奏分离` | Separate voice & music | 分离人声与伴奏 |
| `ShotHighlights` / `镜头高光筛选` | Find highlights | 挑选高光镜头 |
| `DescribeScene` / `画面语义描述 (VLM)` | Describe scenes | 描述画面内容 |
| `EmbedSearch` / `图文向量检索` | Visual search | 以文搜画面 |
| `Ocr` / `画面 OCR 取字` | Read text on screen | 提取画面文字 |
| `FaceLandmarks` / `人脸关键点检测` | Track faces | 人脸追踪 |
| `PersonCluster` / `人物聚类跟随` | Follow people | 人物跟随 |
| `ForegroundMatte` / `前景人像抠像` | Remove background | 智能人像抠像 |
| `MetalFX 4× 超分` | Enhance resolution (4×) | 画质超分（4×） |
| `macOS 原生系统引擎` | Built-in on Mac | Mac 本地原生 |
| Legacy aliases (`历史别名`) | Legacy compatibility | 兼容旧版 |

## 5. Agent & Chat

| English (`en`) | 中文 (`zh-CN`) | Avoid / Notes |
|---|---|---|
| Assistant / Agent | AI 助手 | Replaces `ACP Agent` / `ACP AI 剪辑师` in primary UI copy |
| Editing session | 对话会话 | Avoid `ACP 持久会话` in primary labels |
| New conversation | 新对话 | Replaces `↻ 新会话` |
| Clear chat | 清空对话 | |
| Allow editing | 允许编辑 | Replaces `🔓 工作区读写` |
| Ask only (no edits) | 仅提问（不改片） | Replaces `Read-only review` / `只读审阅` |
| Thinking… | 思考中… | Use `TaskProgress` with Cancel |
| Stopped | 已停止 | |
| Change summary | 修改摘要 | Header/context for `ChangeCard` |
| Restore to before | 还原至此修改前 | One-click revision rollback |
| Ask anything or type `/` for commands, `@` to reference | 输入剪辑指令，`/` 调用命令，`@` 引用素材 | Composer placeholder |
| Command palette | 命令面板 | Global `⌘K` overlay |
| Send to Assistant | 发送给 AI 助手 | Secondary action in `⌘K` |
| Context chip | 上下文标签 | Auto-attached from canvas selection |
| Handshake / Protocol check | 测试连接 | Replaces `测试握手` |

## 6. Feedback & States

| English (`en`) | 中文 (`zh-CN`) | Usage |
|---|---|---|
| Loading… | 加载中… | Initial / async fetch |
| Ready | 就绪 | Idle healthy status |
| Saved | 已保存 | Revision persisted |
| Empty project | 空白项目 | Empty state title |
| Drop media here or describe your edit | 拖入素材，或直接告诉 Viva 你想怎么剪 | Empty project prompt |
| Something went wrong | 出错了 | Generic `ErrorState` title |
| Retry | 重试 | `ErrorState` primary action |
| Track is locked | 轨道已锁定 | Unlock before editing |
| Select a clip first | 请先选择一个片段 | Action guard |
| Passed | 通过 | Video review pass |
| Issues found | 发现问题 | Video review warning/error |

## 7. Brand & Proper Nouns (Do Not Translate)

Keep unchanged in both `en` and `zh-CN`:
- `Viva`
- `macOS`, `Apple Silicon`, `Metal`, `MetalFX`, `CoreAI`, `SpeechAnalyzer`
- `MP4`, `LUT`, `Log`, `3D`, `EQ`, `LUFS`, `dBFS`, `fps`, `IME`
- Keyboard glyph symbols: `⌘`, `⇧`, `⌥`, `⌃`, `⌫`, `↵`, `Esc`
- Track IDs: `V1`, `A1`, `T1`, etc.
