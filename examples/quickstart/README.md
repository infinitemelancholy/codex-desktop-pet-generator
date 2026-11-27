# 鲸鱼娘示例

[![鲸鱼娘，点击播放待机转身](assets/showcase-poster.png)](assets/showcase-turn.mp4)

[打开在线交互展示](https://infinitemelancholy.github.io/codex-desktop-pet-generator/examples/quickstart/showcase.html) · [播放静音转身视频](assets/showcase-turn.mp4) · [离线查看器文件](showcase.html)

## 看完整角色

下载并解压仓库，双击本目录的 `showcase.html`，用 Chrome 或 Edge 打开。点击播放后，鲸鱼娘会在 8 秒内转过一圈。选择任一固定方向可以看她在这个角度的待机，切换方向会保留播放进度。页面使用随仓库提供的多视角渲染，可以离线打开。

## 从正面图制作待机

这个教程从同一角色的正面图、部件蒙版和眼睑素材开始，带你走一遍导入、构建、预览和视频导出。上方查看器展示的是多视角成品。下面的命令重建正面待机。

在 Windows 上准备 Python 3.12、Chrome 或 Edge，以及可在命令行运行的 FFmpeg 和 ffprobe。在仓库根目录运行以下命令。

```powershell
python skills/codex-anime-pet/scripts/setup_models.py --core
python examples/quickstart/run.py --output "$env:LOCALAPPDATA/CodexPetGenerator/quickstart" --preview
```

每次运行都会在 `--output` 指定的位置创建独立子目录。打开其中的 `idle.mp4` 可看 1080p60 的正面待机，`project/` 保存项目，`run.json` 保存构建版本和导出信息。预览页加载后可点击播放，回到终端按 **Ctrl+C** 结束预览。省略 `--preview` 可以只生成视频。需要指定浏览器程序时，传入 `--browser "<浏览器可执行文件路径>"`。

## 素材

| 文件 | 用途 |
| --- | --- |
| `assets/front.png` | 鲸鱼娘三头身正面透明图，用于建立模型。 |
| `assets/front-owners.png` | 与原图逐像素对齐的部件归属图，区分脸、头发、手、衣物等部位。 |
| `assets/eyelids.png` | 待机眨眼时使用的闭眼素材。 |
| `assets/descriptor.json` | 部件、关节和材质的对应关系。 |

作者 **@infinitemelancholy** 提供角色参考图并授权将所选鲸鱼娘素材和衍生展示视频随示例分发。正面图由作者提供的角色参考生成。生成器软件和文档采用 [MIT 许可证](../../LICENSE)。
