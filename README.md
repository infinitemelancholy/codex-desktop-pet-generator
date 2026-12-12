# Codex 桌宠生成器

用角色图制作一个会在桌面上呼吸、眨眼、换装和跳舞的伙伴。每个项目制作一个角色，默认一套服装、Q 版 2.5D 和自然站立待机。可以保留原画比例，也可以为同一角色添加服装或按参考视频编排单人动作。项目和导出的视频保存在本机。

作者 [@infinitemelancholy](https://github.com/infinitemelancholy)。

## 在 Windows 上开始

准备 Python 3.12、支持 WebGL 2 的 Chrome 或 Edge，以及可在终端调用的 FFmpeg 和 FFprobe。VRM 播放器还需要 Node.js 22.12 或更高版本。解压源码，在本文件所在目录打开 PowerShell。

```powershell
python skills/codex-anime-pet/scripts/setup_models.py --core
```

- 从一张角色图开始时，先在本机登记原画，再补全侧背面、被遮挡的部件和关节。图片转 VRM 仍需核对分层和骨位。[图片建模流程](skills/codex-anime-pet/references/vrm-image-model.md)
- 已有绑定好的 VRM 1.0 模型时，可直接[构建本地角色库](#使用已有-vrm-角色和动作)。预览、桌面和视频共用播放器。

## 制作自己的桌宠

在源码目录运行以下命令，把生成器安装为本机 Codex 技能。

```powershell
$skillSource = (Resolve-Path 'skills/codex-anime-pet').Path
python "$skillSource/scripts/install_skill.py" --source "$skillSource"
```

在 Codex 中调用 `$codex-anime-pet`，附上角色图，说明想要的外观和动作。下面是一个示例。

> 用这张图做一个三头身桌宠，保留长发和外套，待机时轻轻呼吸、眨眼。再用我附的视频给她做一段舞，跳完回到待机。

- **角色与服装**　一张正面图即可起步。有侧面、背面或服装细节图时一并附上。想做多套服装，可以给每一套命名，并标明对应的图片。
- **动作与声音**　附上单人动作视频或可访问的视频链接，指出要复刻的人物和片段。生成器按原片时序编排动作。聊天流程默认导出静音透明 WebM。需要保留原声时，分层项目可用 `render-video --audio-source`。
- **预览与安装**　先在本地预览中切换角度、服装和动作，再将选定版本安装到已有的 Codex 桌宠浮窗。安装工具会保留回滚所需的上一版。浮窗里的音符按钮可选择舞蹈，播完后角色回到待机。

### 从聊天里的图片和视频开始

在装有本技能的 Windows 版 Codex 中，一起发送角色图和舞蹈视频即可。优先选全身清楚、遮挡少的单人镜头。动漫角色和照片默认制作成 Q 版 2.5D，头身连成一体的双臂双腿吉祥物使用短肢体流程。四足或无手臂角色仍需单独设计骨架。

首次使用时，Codex 需要在已安装的技能目录准备动作识别模型、播放器和拟合工具。开发者也可在该目录运行以下命令。

```powershell
python scripts/setup_models.py --core --dwpose
python scripts/pet.py vrm-setup
python scripts/pet.py from-chat --image "character.png" --video "dance.mp4"
```

命令按两份输入的内容复用本机项目。遇到 `needs_artwork`，Codex 用图像工具制作透明部件图，检查服装、头发和面部位置，再带上部件图继续。如果主舞者全程入镜且旁人只在边缘短暂出现，生成器会返回自动选择的 `foregroundTrack`。多人同台、轨迹中断或换镜时，Codex 根据 `needs_subject_review` 核对舞者，优先采用用户指定的主体。单独运行命令行需自行提供这些中间结果。

生成器会在正面头部或连体角色的部件图上定位双眼和嘴。检测结果写在 `face` 中，`faceSource` 说明坐标来源。Codex 需检查眨眼、微笑和惊讶时五官的位置。如果定位失败，`faceSource` 为 `unresolved`，成片会标出 `checks.faceReview`。有可见五官时，Codex 从部件图量取坐标并用 `--face` 校正。

返回 `rendered` 后，打开 `output.path` 查看 1920×1080、60 帧/秒的透明视频。`checks` 包含待机和完整舞蹈的手掌遮挡、脚部包围盒重叠、画面边缘和肢体长度检查。待机时还会检查小臂是否被衣服大面积遮住。`needsReview` 为真时，从对应的 `firstReviewSeconds` 附近开始回看。还需检查换向、表情和脚步。生成过程不会覆盖当前桌宠。

完整的角色制作流程见[技能使用说明](skills/codex-anime-pet/SKILL.md)，浮窗的运行条件、安装和恢复步骤见[桌面宿主指南](skills/codex-anime-pet/references/codex-target.md)。

同一份骨架模板可以按角色的分层蒙版定位关节。生成器也能按部件归属检查补画的贴图，避免把头发或配饰一起画进衣服。自己的角色图、拟合后的骨架和贴图都保存在本机。[分层与骨位拟合](skills/codex-anime-pet/references/segmentation.md)

准备正面和侧面角色图时，如果同一束卷发在两张图里都看得清，可以在分层时给它相同的名字。生成器会利用两个视角拟合发束厚度，让发梢跟随头部动作摆动，并在循环待机时衔接。正面图上能辨认的刘海和侧发也可以分别标出，抬手时按各自与掌、袖的深度处理遮挡。

## 预览和导出已有项目

将下面的项目路径、构建版本和输出路径换成自己的值。`status` 显示已有构建，`preview` 在浏览器打开指定版本，`render-video` 默认导出 1920 × 1080、60 fps 的 MP4。

```powershell
$pet = 'skills/codex-anime-pet/scripts/pet.py'
python $pet status --project "<项目目录>"
python $pet preview --project "<项目目录>" --revision "<构建版本>"
python $pet render-video --project "<项目目录>" --revision "<构建版本>" --output "<输出路径>.mp4"
```

有多套服装或动作时，用 `--outfit` 和 `--action` 指定。用 `--yaw` 选择导出角度。如需原声，加上 `--audio-source "<该动作登记的原片路径>"`。仅需本地预览网址时，使用 `preview --no-open`。其余命令可通过 `python $pet --help` 查看。

透明成片用 `--alpha` 导出 WebM。需要保留捕获 PNG 的全部 RGB 和透明度值时，用 `--lossless-rgba`，输出为 VP9 Profile 1，文件通常更大。可用 `ffmpeg -c:v libvpx-vp9 -i <输出.webm> -pix_fmt rgba <帧-%04d.png>` 回读。Windows Edge 中直接显示视频与 Canvas 读取视频使用不同的颜色转换路径。浮窗视觉核对使用直接显示，逐像素验收使用解码回读。

遇到动作中的浮点或拖出的衣片，可用 `audit-appearance` 检查具体姿势。例如下面的命令会保存该动作第 2.5 秒在正面与 45° 的透明截图。支持三角面读回的构建也会记录每个离体区域来自哪些面。

```powershell
python $pet audit-appearance --project "<项目目录>" --revision "<构建版本>" --action "<动作 ID>" --time-ms 2500 --yaw 0 --yaw 45
```

多视角构建的 `multiview-report.json` 会标出哪张登记图与正面轮廓冲突。抬臂或转身后露出袖里、领口或裙里时，可以为同一角色和服装补画该部件的反面，再将这张图登记到相应位置。具体的相机、蒙版和来源字段见[多视角构建约定](skills/codex-anime-pet/references/project-contract.md)。

新版多视角模型会随图集保存每处颜色的来源。`audit-appearance` 可据此定位连在身体上的缺色，并列出影响最大的部件、正反面、角度和原片时刻。合法画进角色的品红色可以正常通过。旧模型缺少来源记录时，报告会标出无法判定的项目。

有些破洞只在角色抬手、分腿或转身时出现。多视角构建会用已登记的不透明原画材质保住移动表面的轮廓。检查这类画面时，报告中的 `transparentCoverage` 会显示哪些位置有表面却被方向遮罩擦除、哪些位置在源图中本来就是透明的，以及遮罩后方是否还有可见衣料。它也分别记录封闭孔和连到轮廓外缘的缺口。旧构建缺少相应渲染信息时会标为 `unavailable`。

只在快速动作中闪现一帧的碎片，可以用 `--source-exposures` 检查。例如 `python $pet audit-appearance --project "<项目目录>" --revision "<构建版本>" --action "<动作 ID>" --source-exposures --yaw 0 --yaw 45` 会核对正面和 45° 的全部源曝光。报告保留每个方向的计数和异常图。相邻曝光间的插值姿势仍要在连续播放中检查。

## 可选模型与开发入口

- **图像分层**　`python skills/codex-anime-pet/scripts/setup_models.py --sam2` 安装 SAM 2。用角色图和语义描述生成部件蒙版，查看结果后可以按区域修正。[分层指南](skills/codex-anime-pet/references/segmentation.md)
- **视频姿态**　`python skills/codex-anime-pet/scripts/setup_models.py --dwpose` 安装 DWPose。模型权重和依赖缓存在本机。视频链接导入使用 FFmpeg 和 yt-dlp，哔哩哔哩链接还需 Playwright 及本机 Chrome 或 Edge。[项目及素材指南](skills/codex-anime-pet/references/project-contract.md)
- **手臂前后伸展**　默认从原片的二维关节解算动作。需要比较镜头方向上的伸手或收臂时，运行 `python skills/codex-anime-pet/scripts/setup_models.py --pose-depth`，再给 `analyze-motion` 加上 `--pose-depth required`。对照原片检查手掌经过脸、领口和躯干时的前后关系。动作报告记录采用估测深度的实际帧数。
- **源码与测试**　[命令行和构建工具](skills/codex-anime-pet/scripts/) · [浏览器与桌面播放器](skills/codex-anime-pet/assets/runtime/) · [测试](tests/) · [Windows 自动检查](.github/workflows/verify.yml)

## 使用已有 VRM 角色和动作

可在 Windows 本地从命令行构建 VRM 1.0 角色包。同一份 VRMA 动作可以驱动多套服装。准备带骨骼和内嵌材质的 VRM 文件、内嵌数据的 VRMA 文件，以及 Node.js 22.12 或更高版本。

从图片制作 VRM 时，先对齐角色视图，标出可见部件和人体关节，再用实验命令 `image-model` 生成各套服装。已有 VRM 可直接进入下面的构建步骤。两种输入共用动作、播放器和版本库。使用 `vrm-review-parts` 可比较完整角色与单独的材质部件。[图片建模配方](skills/codex-anime-pet/references/vrm-image-model.md) · [部件检查](skills/codex-anime-pet/references/vrm-part-review.md)

```powershell
$skill = Resolve-Path 'skills/codex-anime-pet'
$cli = Join-Path $skill 'scripts/pet.py'
python $cli vrm-setup
$library = "$env:LOCALAPPDATA/CodexPetGenerator/my-vrm-pet"
$build = python $cli vrm-build --library $library --model default '<角色.vrm>' --action dance '舞蹈' '<动作.vrma>' | ConvertFrom-Json
python $cli vrm-preview --library $library --revision $build.revision
```

打开终端显示的本地预览地址。多套服装可以重复传入 `--model <服装ID> <文件>`。要更新发饰，用新模型重建，再激活刚才预览过的版本。桌面播放器使用同一份模型、动作和渲染代码，音符菜单可换装和点播。

参考舞蹈先用 `analyze-motion` 导出带原片时间的关节观测，再运行 `vrm-reference-motion --observations <观测.json> --model <角色.vrm> --output <舞蹈.vrma>`，将生成的动作传给 `vrm-build`。多人同镜时用 `--actor-track-id` 指定舞者，跨镜头也可用 `--selection` 传入逐帧核对的舞者索引。命令返回实际观测和保持上一姿势的帧数。脚步是否对应原片，需要在播放器里对照角色与完整参考片段。能执行本地命令的其他 agent 也可调用同一入口，按 JSON 返回值取文件和版本号。

```powershell
python $cli vrm-activate --library $library --revision $build.revision
python $cli inspect-host
python $cli vrm-native --library $library --host '<上一步的 hostId>'
```

原生入口要求已选中的 Codex 桌宠浮窗可见。若该窗口已有自定义播放器，先通过它自己的停止入口释放浮窗。保持原生播放命令运行，在另一个终端激活新版本或执行 `vrm-rollback --library $library`。查看角色库中的 `host-status.json` 可核对浮窗实际读取的版本、服装、模型与动作哈希。停止原生播放会恢复原宿主精灵。安装为本机技能后，可在该技能的 `assets/vrm-player` 目录执行同样的 npm 构建。

### 替换已有模型的一张贴图

在模型的 UV 布局上绘制新 PNG，使用模型内的材质名称。命令复制原模型，写入新材质，并返回新模型和 PNG 的 SHA-256。每次从同一个基础模型生成新版本。更换图案后，可用上面的 `vrm-build` 把输出加入角色库，预览、激活和回滚使用同一个版本号。

```powershell
python $cli vrm-retexture --input '<基础模型.vrm>' --material '<发饰材质名>' --texture '<新版图案.png>' --output '<新款.vrm>'
```

### 独立桌面窗口与视频

Windows x64 上能运行本地命令的 agent 可以直接启动独立的透明 WebView2 窗口。右键菜单提供换装、动作和关闭。首次启动会获取固定版本的 WebView2 SDK，运行需要系统的 Evergreen Runtime。也可将同一播放器的画面导出为带透明通道的 WebM，导出需要本机 Chromium 浏览器和 FFmpeg。

```powershell
python $cli vrm-window --library $library --revision $build.revision --outfit default
python $cli vrm-export --library $library --revision $build.revision --outfit default --action dance --output dance.webm
```

在「我的智能伙伴」选中本地卡片后，使用 `inspect-host` 确认当前伙伴。若只有迷你栏而没有原生角色按钮，`vrm-native` 会读取本机已选 ID，把模型放在原生对话和语音栏上方。拖动角色可移动整组控件，白底音符可点播动作、停止或换装。「自定义」控制模型宽度。切换到其他伙伴会解除该绑定。

Blender 和 VRM Add-on 用于离线编辑模型。运行 `blender --background --python-exit-code 2 --python <技能目录>/scripts/blender_vrm.py -- input.vrm editable.blend` 可保存可编辑工程，交换输入输出格式可导出 VRM。直接导入 VRM、换贴图、播放和导出视频都可独立运行。

### 在 Codex 的「我的智能伙伴」中显示

桌面播放器和设置页的本地伙伴卡片可以单独使用。需要卡片时，选一套已确认的服装，运行以下命令。它会新建一个目录，已有同名伙伴会保留。

```powershell
$homeDir = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $HOME '.codex' }
python $cli vrm-card --library $library --revision $build.revision --outfit default --id my-pet --name '我的桌宠' --description '日常装' --output (Join-Path $homeDir 'pets')
```

打开「设置 → 迷你界面和智能伙伴」，刷新「我的智能伙伴」并选中卡片。卡片包含待机、跑动、挥手等标准动画和 16 个注视方向。要在桌面播放自定义舞蹈和换装，请用 `inspect-host` 读取选中后的实际 ID，再按[本机安装说明](skills/codex-anime-pet/references/codex-target.md)连接播放器。

## 许可与署名

生成器源码和文档采用 [MIT 许可证](LICENSE)。外部组件及其上游许可证列在 [NOTICE](NOTICE)。
