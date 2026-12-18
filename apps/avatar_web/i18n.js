"use strict";

// English source strings also serve as keys. Keep user content out of the catalogue.
const languageKey = "sightar.language";
const zhMessages = {
  "Used by {0}": "使用中 · {0}",
  "Not assigned": "未使用",
  "Delete voice": "删除音色",
  "Replacement voice": "替代音色",
  "Choose a voice": "请选择音色",
  "Replace and delete": "替换并删除",
  "Choose a new voice for {0} before deleting this one.":
    "该音色正在被 {0} 使用。请先选择替代音色。",
  "Voice assignments changed. Refresh and try again.":
    "音色绑定已变化，请刷新页面后重试。",
  "Choose another available voice.": "请选择其他可用音色。",
  "First preview loads Qwen3-TTS. Built-in voices use a synthesized reference.":
    "首次试听会加载 Qwen3-TTS。内置音色使用合成的参考语音。",
  "Speech engine": "语音合成引擎",
  "Standard · Piper / Melo / ZipVoice": "标准 · Piper / Melo / ZipVoice",
  "Qwen3-TTS is unavailable. Check the worker configuration.":
    "Qwen3-TTS 不可用，请检查独立服务配置。",
  Expression: "表情基调",
  "Follow the audio": "根据音频判断",
  Neutral: "中性自然",
  Serious: "严肃",
  Reflective: "沉静",
  Warm: "温暖",
  Direction: "表演编排",
  "Fixed prompt": "固定提示词",
  "From audio": "根据音频自动编排",
  "JSON timeline": "JSON 时间轴",
  "Analyze audio": "分析音频",
  "Analyze again": "重新分析",
  "Cancel analysis": "取消分析",
  "Import JSON": "导入 JSON",
  "Edit timeline": "编辑时间轴",
  "Performance timeline": "表演时间轴",
  Segments: "分段",
  "Start (s)": "开始（秒）",
  "End (s)": "结束（秒）",
  "Segment prompt": "本段提示词",
  "Split segment": "拆分本段",
  "Merge with next": "与下一段合并",
  "Times use the audio clock. Changes start on the next 0.5 s window. Editing a boundary adjusts the adjacent segment.":
    "时间以音频为准，提示词从对应的 0.5 秒窗口起点生效。修改分界点会联动相邻片段。",
  "Export JSON": "导出 JSON",
  "Apply timeline": "应用时间轴",
  "Visual baseline · Auto direction": "视觉基础描述 · 自动编排",
  "In English, describe appearance, clothing, background and light. Leave blank to follow the portrait.":
    "建议用英文描述外形、服装、背景和光照。留空时沿用参考图。",
  "Use a JSON array of 1–2048 segments.": "请使用含 1 到 2048 段的 JSON 数组。",
  "Check time_range and prompt in segment {0}.":
    "请检查第 {0} 段的 time_range 和 prompt。",
  "Use continuous ranges with at least one inference window per segment.":
    "时间轴须从 0 开始、无空隙或重叠，且每段至少覆盖一个推理窗口起点。",
  "Timeline ends at {0} s. Audio lasts {1} s.":
    "时间轴结束于 {0} 秒，音频长度为 {1} 秒。",
  "Timeline exceeds 4 MiB.": "时间轴大小超过 4 MiB。",
  "Analyzing phrasing and pauses…": "正在分析语音节奏和停顿…",
  "{0} segments · {1} s": "{0} 段 · {1} 秒",
  "Auto-direct & play": "自动编排并播放",
  "Generate directly, or analyze first to preview and edit.":
    "可直接生成播放，也可先分析音频，逐段试听和编辑。",
  "Import a timeline that matches the audio duration.":
    "请导入与音频时长一致的时间轴。",
  "Merged prompt is too long.": "合并后的提示词过长。",
  "Invalid JSON file.": "JSON 格式无效。",
  "Could not build the timeline. Check the audio and avatar.":
    "编排失败，请检查音频和数字人资料。",
  "Audio analysis disconnected.": "音频分析连接已断开。",
  "Check the timeline format, segments and audio length.":
    "请检查时间轴格式、分段和音频时长。",
  "Shorten each segment to 4096 tokens or fewer.":
    "单段提示词超出 4096 token，请缩短。",
  "Preparing {0} segments. New prompts need encoding…":
    "正在准备 {0} 段表演，首次使用的提示词需要编码…",
  "Saved, but the engine could not load. Review your prompts or restore defaults.":
    "设置已保存，但引擎加载失败。请检查提示词或恢复默认值。",
  Settings: "设置",
  "VIDEO INFERENCE": "视频推理",
  "Video prompts apply to all avatars on this computer. Saving changes to the active engine reloads it.":
    "视频提示词对本机所有数字人生效。保存当前引擎的修改后，该引擎会重新加载。",
  "Restore engine defaults": "恢复当前引擎默认值",
  "Restore default": "恢复默认值",
  "Discard changes": "放弃修改",
  "Save changes": "保存修改",
  "Idle prompt": "待机提示词",
  "Speaking scene": "说话场景",
  "Speaking motion": "说话动作",
  "Idle scene": "待机场景",
  "Idle motion": "待机动作",
  "Prompts cannot be empty.": "提示词不能为空。",
  "Unsaved changes": "有未保存的修改",
  "Speech also drives live chat. Use English to describe movement and expression.":
    "实时聊天使用「自然说话」提示词。建议使用英文描述动作和表情。",
  "Keep the shot, subject and audio tags consistent between scene and motion prompts.":
    "请保持场景和动作提示词中的镜头、人物和音频标签一致。",
  "Could not load settings. Reopen this page to retry.":
    "读取设置失败，请重新打开本页。",
  "Settings changed elsewhere. Reload before saving.":
    "设置已在其他页面修改，请刷新后再保存。",
  "Could not save settings. Check your prompts.": "保存失败，请检查提示词。",
  "Saved. Reloading the video engine…": "已保存，视频引擎正在重新加载…",
  "Settings saved.": "设置已保存。",
  "Could not save settings. Check the connection.": "保存失败，请检查连接。",
  Sightar: "心可达",
  AVATAR: "数字人平台",
  "NVFP4 / INT8 / 32 px overlap": "NVFP4　/　INT8　/　32 px 重叠",
  "Sightar · Avatar Studio": "心可达 · 数字人工作台",
  Performance: "表演模式",
  Speech: "自然说话",
  "Expressive speech": "生动讲述",
  Singing: "演唱",
  "Output resolution": "输出分辨率",
  "Video engine": "视频推理引擎",
  "Engine busy. Try again shortly.": "推理服务忙，请稍后切换。",
  "Local inference · 24 FPS · Vidu S3": "本地推理 · 24 FPS · Vidu S3",
  Navigation: "切换页面",
  Studio: "工作台",
  "Live Chat": "实时聊天",
  Avatars: "数字人管理",
  Videos: "成品管理",
  "Load models": "加载推理模型",
  "Connecting…": "连接服务中",
  "Avatar preview": "数字人预览",
  Preview: "人物预览",
  Replay: "重播",
  "Replay position": "重播进度",
  "Avatar Studio": "数字人工作台",
  "Use sample audio": "恢复示例音频",
  Avatar: "数字人",
  "Loading…": "正在读取…",
  "Choose avatar": "选择数字人",
  "Loading chat model…": "正在加载对话模型…",
  "Clear chat": "清空对话",
  "Chat history": "聊天记录",
  "Type a message and press Enter": "输入消息，按 Enter 发送",
  Message: "消息",
  Send: "发送",
  "Start voice chat": "开启语音对话",
  Interrupt: "打断",
  "You can also type a message.": "也可以直接输入文字",
  Audio: "驱动音频",
  "Upload audio": "上传音频",
  "Preview audio": "试听",
  "WAV, MP3 and more. Long files upload in chunks. Finished clips are saved to Videos.":
    "支持 WAV、MP3 等 · 长音频分块上传 · 完成后自动保存至成品管理",
  "Render speed": "生成速度",
  "First frames": "首批生成",
  "Frames received": "接收帧数",
  "Generate & play": "生成并播放",
  "Preparing local inference…": "正在准备本地推理服务…",
  Refresh: "刷新列表",
  "Play video": "播放成品",
  "Download MP4": "下载 MP4",
  Delete: "删除",
  Close: "关闭",
  "Add voice": "上传音色",
  "＋ New avatar": "＋ 新建数字人",
  "My voices": "我的音色",
  "Manage avatars →": "进入数字人管理 →",
  "New avatar": "新建数字人",
  "Click the center of the lips. Use the arrow keys to fine-tune.":
    "点击嘴唇中心定位，方向键微调",
  "Choose or drop a photo": "选择或拖入照片",
  "Change photo": "更换照片",
  "Adjust crop": "调整构图",
  "After cropping, click the center of the lips.": "裁剪后点击嘴唇中心定位",
  Name: "姓名",
  "e.g. Alex": "例如，小映",
  Role: "身份",
  "e.g. Travel guide": "例如，旅行向导",
  "Personality and speaking style": "性格与说话方式",
  "Friendly and outgoing. Shares local stories and keeps answers short.":
    "例如，热情健谈，喜欢分享当地故事，回答简洁。",
  Greeting: "聊天开场白",
  "Hi! What would you like to talk about?": "你好！今天想聊点什么？",
  "Chat voice": "聊天音色",
  "＋ Add voice": "＋ 上传音色",
  "▷ Preview": "▷ 试听",
  "Preview the greeting. Studio uses the original uploaded audio.":
    "试听当前开场白 · 工作台仍使用上传的原声",
  Cancel: "取消",
  "Save avatar": "保存数字人",
  "Choose or drop a recording": "选择或拖入录音",
  "Use a clear recording of yourself or a speaker who gave permission. Aim for 5–10 seconds without music or echo. Audio and transcripts stay on this device.":
    "请使用本人或获授权的清晰单人录音。建议 5–10 秒，避免音乐和混响。录音和识别文字保存在本机。",
  "Start (s)": "起点（秒）",
  "Length (s)": "时长（秒）",
  "Play original": "听原声",
  "Voice name": "音色名称",
  "Name this voice": "为音色起个名字",
  "Transcript · Check against the recording": "识别文字 · 请核对原声",
  "Automatic transcription. Edit to correct any mistakes.":
    "上传后自动识别，可手动修正",
  "Test sentence": "试听新句子",
  "Hi, nice to meet you! What would you like to talk about today?":
    "你好，很高兴认识你！今天想聊点什么呢？",
  "▷ Test voice": "▷ 试听合成",
  "Save voice": "保存音色",
  "Delete avatar": "删除数字人",
  "Confirm deletion": "确认删除",
  "Fill frame": "居中铺满",
  "Drag or use arrow keys to move. Scroll or pinch to zoom.":
    "拖动或用方向键移动照片，滚轮或双指缩放",
  "Zoom out": "缩小",
  "Photo zoom": "照片缩放",
  "Zoom in": "放大",
  "Drag to reposition. Scroll or pinch to zoom.":
    "拖动照片调整位置，滚轮或双指缩放",
  "Apply crop & mark lips": "确认构图，定位嘴部",
  "Local inference · 24 FPS · FAST8 + 256 px mouth detail":
    "本地推理　·　24 FPS　·　FAST8 + 局部 256",
  "LOCAL VIDEO LIBRARY": "本地视频库",
  "AVATAR LIBRARY": "数字人资料库",
  "AVATAR   /   LIVE CHAT": "数字人 · 实时聊天",
  "AVATAR   /   LIVE STUDIO": "数字人 · 工作台",
  "Interface language": "界面语言",
  Stop: "停止",
  Offline: "服务离线",
  "Choose an avatar": "请选择数字人",
  "Dark borders will appear in the video. Use Fill frame to remove them.":
    "深色留边会保留在画面中，可点「居中铺满」去除",
  "Choose audio at least 0.1 seconds long.": "请选择至少 0.1 秒的音频",
  "Audio and photos are processed locally.": "音频与照片只在本机处理",
  "Unable to read this file. Choose another or restore the sample.":
    "无法读取素材，请更换文件或恢复示例",
  "Playback ended": "播放结束",
  "Playback ended. Save failed. Check disk space and PyAV.":
    "播放完成 · 本地保存失败，请检查磁盘空间和 PyAV",
  "Saved to Videos. Drag the timeline to replay.":
    "已保存至成品管理 · 可拖动进度条重播",
  "Playback ended. Drag the timeline to replay.": "播放完成 · 可拖动进度条重播",
  "Could not decode a video frame.": "视频帧解码失败",
  "Reply started in {0} s · Audio and video in sync":
    "回复起播 {0} 秒 · 音画同步播放",
  Playing: "播放中",
  Buffering: "缓冲中",
  Replaying: "正在重播",
  "Connecting to the local inference service…": "正在连接本地推理服务…",
  "Uploading audio · {0}%": "正在上传音频 · {0}%",
  "Upload complete. Waiting for inference…": "音频上传完成，等待推理…",
  "Audio upload failed. Please try again.": "音频上传失败，请重试",
  "Model ready. Generating…": "模型已常驻，正在生成…",
  "Preparing avatar. First use may take a moment…":
    "正在准备数字人，首次使用可能需要一些时间…",
  "Incomplete video. Please try again.": "视频不完整，请重试",
  "Saved to Videos · {0} GB VRAM": "已保存至成品管理 · 显存 {0} GB",
  "Video complete. Save failed. Check disk space and PyAV.":
    "生成完成，但本地保存失败，请检查磁盘空间和 PyAV",
  "Video frames arrived out of order.": "视频帧顺序错误",
  "Receiving frames. Audio and video will start together.":
    "正在接收画面，音视频将同步起播",
  "Upload chunk too large. Hard refresh and try again.":
    "上传数据块过大，请强制刷新页面后重试",
  "Disconnected ({0}). Check the local service.":
    "连接已断开（{0}），请检查本地服务",
  "Playback failed. Restart playback.": "播放失败，请重新启动播放",
  Stopped: "已停止",
  "Release to play from here": "松开后从此处播放",
  Seeking: "定位中",
  "Seeking…": "正在定位…",
  Idle: "待机中",
  "Hi! I'm listening. What's on your mind?": "你好！我在听。想聊点什么？",
  "Choose an avatar first.": "请先选择数字人。",
  "Mute mic": "关闭麦克风",
  "Speak to interrupt. Stay near the mic when using speakers.":
    "可直接说话打断 · 外放时请靠近麦克风",
  "Listening · Pause to send": "正在听 · 停顿后自动发送",
  "Mic on · Pause to send": "正在聆听 · 停顿后自动发送",
  "Start voice chat or type a message.": "点击开启连续语音对话，或直接输入文字",
  "Remote model · Chat text is sent to the configured service":
    "外部模型 · 对话文本将发往已配置的服务",
  "Local · {0}": "本机 · {0}",
  "Click Load models above to start chatting.":
    "点击顶部「加载推理模型」开始聊天",
  "Chat model failed to load. Check the server log.":
    "对话模型加载失败，请检查服务日志",
  "Loading speech and chat models…": "正在加载语音和对话模型…",
  "Chat service offline": "对话服务离线",
  "Chat history stays on this page.": "对话记录仅保留在当前页面",
  "Chat cleared": "已清空对话",
  Interrupted: "已打断",
  "Reply finished": "回复结束",
  "Reply complete · Recent turns in context: {0}":
    "回复完成 · 已保留最近 {0} 轮上下文",
  Thinking: "思考中",
  Transcribing: "识别语音",
  "Thinking…": "正在思考…",
  "Transcribing…": "正在识别语音…",
  "Chat disconnected. Please try again.": "对话连接已断开，请重试",
  "Missing video frames.": "视频帧不完整",
  "Incomplete reply.": "未收到完整回复",
  "Preparing video": "准备画面",
  "Speech ready. Generating video…": "语音已合成，正在生成画面…",
  "Encoding new avatar. This may take a moment…":
    "正在编码新人物，首次加载需要一些时间…",
  "First frame in {0} s · Synchronized audio": "首张画面 {0} 秒 · 语音同步播放",
  "Invalid reply. Please try again.": "回复数据异常，请重试",
  "Could not start chat. Check your audio device and local service.":
    "无法建立对话，请检查音频设备或本机服务",
  "Mic on · Up to 18 seconds per turn": "麦克风已开启 · 每次最多说 18 秒",
  "Microphone unavailable. Check browser permissions or type a message.":
    "麦克风不可用，请检查浏览器权限，或使用文字输入。",
  "Interrupted by voice": "语音打断",
  Listening: "正在听",
  "Could not process the recording. Please try again.": "录音处理失败，请重试",
  "Default voice": "默认音色",
  "Voice not installed. Run scripts/setup_avatar_chat.py.":
    "音色未安装，请运行 scripts/setup_avatar_chat.py",
  "■ Stop": "■ 停止",
  "Synthesizing…": "正在合成…",
  "Preview disconnected. Please try again.": "试听连接已断开，请重试。",
  "Playing · {0}": "正在播放 · {0}",
  "Playback failed. Please try again.": "播放失败，请重试。",
  "Profile changed. Refresh and try again.": "资料已变更，请刷新后重试。",
  "Could not save. Check the local service.": "无法保存，请检查本机服务。",
  "Avatars: {0} · Stored locally": "共 {0} 位 · 资料保存在本机",
  "No avatars yet. Select New avatar to get started.":
    "还没有数字人，点击「新建数字人」开始。",
  "✓ Selected": "✓ 当前使用",
  "No personality set": "未设置性格",
  Edit: "编辑",
  "Open studio": "去工作台",
  Select: "使用",
  "Create an avatar first.": "暂无数字人，请先创建。",
  "No avatars": "暂无数字人",
  "Create one in Avatars.": "请在数字人管理中创建",
  "Selected {0}": "已选择 {0}",
  "Click the center of the lips · {0}, {1}": "点击嘴唇中心定位 · {0}, {1}",
  "Edit avatar": "编辑数字人",
  "Choose a photo up to 32 MB.": "请选择 32 MB 以内的照片",
  "Could not save the crop. Select the photo again.":
    "无法保存构图，请重新选择照片",
  "Could not read the photo. Choose another file.": "无法读取照片，请更换文件",
  "Choose a photo first.": "请先选择照片",
  "Enter a name.": "请填写姓名",
  "Saved. The new photo and idle video will be prepared when you load the models.":
    "已保存 · 下次加载模型时会自动准备新照片和待机视频",
  "Saved. Preparing the photo and idle video using cached data when available.":
    "已保存 · 系统将自动准备新照片和待机视频，已有缓存会复用",
  "Delete the photo and profile for “{0}”? This cannot be undone.":
    "确定删除「{0}」的照片和人物设定吗？此操作无法撤销。",
  "Connection lost. Please try again.": "处理连接已断开，请重试。",
  "Custom · {0}": "自定义 · {0}",
  " (not installed)": "（未安装）",
  "Delete “{0}” and its saved recording and transcript?":
    "删除音色「{0}」及本地录音和识别文字？",
  "Voice deleted": "已删除音色",
  "Transcribing on this device…": "正在本机识别录音…",
  "Check the transcript, then test the voice with a new sentence.":
    "请核对识别文字，再用新句子试听音色。",
  "No speech detected. Enter the transcript or select a different segment.":
    "未识别到文字，请手动填写或重新选段。",
  "Reading recording…": "正在读取录音…",
  "Recordings must be 32 MB or smaller.": "录音不能超过 32 MB。",
  "Choose a recording between 2 seconds and 3 minutes.":
    "请选择 2 秒至 3 分钟的录音。",
  "Could not decode the recording. Try a WAV or MP3 file.":
    "无法解码，请换用 WAV 或 MP3 文件。",
  "The transcript will update when you finish editing.":
    "完成输入后将重新识别。",
  "Saving…": "正在保存…",
  "Generating the test sentence…": "正在合成新句子…",
  "Preview uses this recording and the corrected transcript.":
    "试听使用当前录音和校对后的文字。",
  "Voice saved. Click Save avatar to apply it.":
    "音色已保存，点「保存数字人」应用到当前人物。",
  "Saved “{0}”. Select it when editing an avatar.":
    "已保存「{0}」，可在编辑数字人时选择。",
  "Play {0}": "播放 {0}",
  "Delete “{0}” from this device? This cannot be undone.":
    "删除本机成品「{0}」？此操作无法撤销。",
  "Could not delete. Close any player using this file and try again.":
    "删除失败，请关闭正在使用该文件的播放器后重试",
  "Loading local videos…": "正在读取本机成品…",
  "Videos: {0} · {1} MB · Local folder data/works":
    "共 {0} 部 · {1} MB · 本机 data/works",
  "No videos yet. Completed Studio videos are saved locally in data/works.":
    "暂无成品。工作台完整生成的视频会自动保存到本机 data/works。",
  "Could not load videos. Check the local service.":
    "无法读取成品，请检查本机服务",
  "Huayan · Gentle female": "华言 · 温和女声",
  "Qingyin · Bright female": "清音 · 明亮女声",
  "Xiaoya · Lively female": "小雅 · 轻快女声",
  "Chaowen · Male": "超文 · 男声",
  "Voice unavailable. Run scripts/setup_avatar_chat.py.":
    "缺少音色，请运行 scripts/setup_avatar_chat.py",
  "Run scripts/setup_avatar_chat.py to install the voice model.":
    "请运行 scripts/setup_avatar_chat.py 安装参考音色模型。",
  "Enter some preview text.": "请输入试听文字",
  "This voice was deleted.": "音色已删除",
  "Save or delete failed. Check the image and details, or refresh and try again.":
    "保存或删除失败，请检查图片与资料，或刷新后重试。",
  "Enter a unique voice name of 1–32 characters.":
    "请填写 1–32 字的独立音色名称。",
  "That voice name already exists. Choose a different name.":
    "音色名称已存在，请换个名字。",
  "“{0}” uses this voice. Choose a different voice and save the avatar first.":
    "「{0}」正在使用该音色，请先切换音色并保存数字人。",
  "Voice not found. Refresh the page.": "音色不存在，请刷新页面。",
  "Loading models": "正在加载模型",
  "Capturing CUDA graphs": "正在捕获 CUDA Graph",
  "Preparing idle video": "准备待机画面",
  "Warming up chat": "预热连续对话",
  "Checking streaming": "正在验证流式推理",
  "Synthesis failed. Check the voice model and greeting.":
    "无法合成，请检查音色模型和开场白。",
  "Invalid request.": "请求无效",
  "Select 2–15 seconds of audio.": "请选择 2–15 秒的录音。",
  "Recording too quiet. Use a clear voice sample.":
    "录音音量过低，请使用清晰的人声。",
  "Enter the words spoken in the recording.": "请填写与录音一致的文字。",
  "Enter a test sentence.": "请填写试听内容。",
  "Check the audio and transcript.": "请检查音频和文字。",
  "Voice processing failed. Check the local model and recording.":
    "音色处理失败，请检查本地模型与录音。",
  "Preparing avatar": "正在准备数字人",
  Ready: "模型已就绪",
  "Setup failed. Will retry on use.": "预处理失败，使用时重试",
  "Checking avatar cache": "检查数字人编码",
  "Warmup failed. Check the log.": "预热失败，请查看服务日志",
  "Load the models first.": "请先加载推理模型",
  "Invalid chat input.": "对话输入无效。",
  "Invalid input. Provide complete audio at least 0.1 seconds long.":
    "输入无效，请使用至少 0.1 秒的完整音频。",
  "The model is busy. Try again shortly.": "推理服务正在工作，请稍后再试。",
  Chatting: "对话中",
  Generating: "生成中",
  "Switching avatar": "正在切换人物",
  "Inference failed. Check server logs and available GPU memory.":
    "推理失败，请检查服务日志和可用显存。",
  "Low GPU memory. Lowering resolution": "显存不足，正在降低分辨率",
  "Low GPU memory. Switching to a lower resolution. Retry when ready.":
    "显存不足，正在降低分辨率，请等待模型就绪后重试。",
  "Not loaded": "推理未加载",
  "Chat is not ready. Try again shortly.": "对话模型尚未就绪，请稍后再试。",
  "Speak for up to 20 seconds.": "请说一段不超过 20 秒的话。",
  "I missed that. Please say it again.": "没有听清，请再说一次。",
  "Voice not found. Run scripts/setup_avatar_chat.py.":
    "缺少该音色，请先运行 scripts/setup_avatar_chat.py",
  "Could not reply. Check language and speech services.":
    "无法生成回复，请检查语言模型和语音服务。",
};
const enMessages = new Map(
  Object.entries(zhMessages).map(([en, zh]) => [zh, en]),
);
let uiLanguage = "en";
try {
  if (localStorage.getItem(languageKey) === "zh-CN") uiLanguage = "zh-CN";
} catch {}

// Remember the last formatted version of each status for live switching.
const formattedStatuses = new Map();
function tr(key, ...values) {
  const template =
    uiLanguage === "zh-CN" && Object.hasOwn(zhMessages, key)
      ? zhMessages[key]
      : key;
  const text = template.replace(/\{(\d+)\}/g, (match, i) => values[i] ?? match);
  if (values.length && Object.hasOwn(zhMessages, key))
    formattedStatuses.set(key, { values, text });
  return text;
}

function localizeStatus(node) {
  const old = node.textContent;
  for (const [key, entry] of formattedStatuses) {
    if (entry.text === old) {
      node.textContent = tr(key, ...entry.values);
      return;
    }
  }
  const key = enMessages.get(old) ?? old;
  if (Object.hasOwn(zhMessages, key)) node.textContent = tr(key);
}

// Gateway statuses and errors are Chinese for compatibility with existing clients.
function serviceText(text) {
  if (uiLanguage === "zh-CN" || !text) return text;
  const inUse = /^「(.+)」正在使用该音色，请先切换音色并保存数字人。$/.exec(
    text,
  );
  if (inUse)
    return tr(
      "“{0}” uses this voice. Choose a different voice and save the avatar first.",
      inUse[1],
    );
  return enMessages.get(text) ?? text;
}

// Bind only the original markup, before user profiles or chat messages are inserted.
const staticLabels = [];
function bindMarkup(root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const key = node.data.trim().replace(/\s+/g, " ");
    if (!Object.hasOwn(zhMessages, key)) continue;
    const prefix = node.data.match(/^\s*/)[0],
      suffix = node.data.match(/\s*$/)[0];
    staticLabels.push(() => {
      if (node.parentNode) node.data = prefix + tr(key) + suffix;
    });
  }
  for (const node of root.querySelectorAll(
    "[aria-label],[title],[placeholder]",
  )) {
    for (const attr of ["aria-label", "title", "placeholder"]) {
      const key = node.getAttribute(attr);
      if (key && Object.hasOwn(zhMessages, key))
        staticLabels.push(() => node.setAttribute(attr, tr(key)));
    }
  }
}
bindMarkup(document);
for (const template of document.querySelectorAll("template"))
  bindMarkup(template.content);

const languageSelect = document.getElementById("language");
function applyLanguage() {
  document.documentElement.lang = uiLanguage;
  languageSelect.value = uiLanguage;
  for (const render of staticLabels) render();
}
applyLanguage();
languageSelect.addEventListener("change", () => {
  uiLanguage = languageSelect.value;
  try {
    localStorage.setItem(languageKey, uiLanguage);
  } catch {}
  applyLanguage();
  for (const id of [
    "model",
    "flag",
    "message",
    "brain",
    "previewVoice",
    "voiceNote",
    "editTitle",
    "mouthNote",
    "cropTip",
    "sampleVoice",
    "hearReference",
    "importStatus",
  ])
    localizeStatus(document.getElementById(id));
  window.dispatchEvent(new Event("sightar-language"));
});
