# 风暴里的大浪 · Storm Wave in Blender

![成片里的大浪](docs/wave.webp)

原片是一段 43 秒的手机视频：人站在军舰的驾驶室里，隔着玻璃拍船头，迎面立起一道大浪，把整条船盖住。

这个仓库用 Blender 和一套自己写的流体模拟，把它从头做了一遍。船、海、水花、玻璃上的水和雨刮全在里面，代码和模型都可以拿去用。完整的片子在 [Releases](../../releases/latest)。

制作过程写成了一篇文章：**[我是怎么从零做出这片海的](docs/making-of.md)**。前半篇讲每一步怎么做、哪里翻过车，后半篇教你怎么指挥自己的 AI 也做一次，提示词可以直接抄。它还有[网页版](https://neohotaru.github.io/storm-wave-blender/)，多了动画和可以拖动的对比图。

[English below](#english)

## 先看这个

![定格在大浪立起来的那一刻，镜头从船里飞到浪的背后](docs/orbit.webp)

到 [Releases](../../releases/latest) 下载 **`storm_wave_frozen_0498.blend`**（104 MB，需要 Blender 5.1 或更新），打开以后按空格。

时间停在大浪立起来的那一刻，镜头从手机的位置飞出去，绕到浪的背后。上面的动图就是用这个文件渲的。

![在 Blender 里打开的样子](docs/viewport.jpg)

文件里有两个场景，在右上角的场景菜单切换：

| 场景 | 内容 |
|---|---|
| `1_OUTSIDE` | 模拟出来的整块海面和船，随便转着看。隐藏 `SEA`、勾上 `SEA_CUT_OPEN`，可以把海切开看浪的里面 |
| `2_PHONE` | 片子这一帧真正渲染的东西，按 F12 出图。出来的是合成之前的画面，还没有水雾、玻璃和手机画质 |

<table>
  <tr>
    <td width="33%"><img src="docs/phone.jpg" alt="手机视角" /><br /><sub>手机视角，合成之前</sub></td>
    <td width="33%"><img src="docs/behind.jpg" alt="从浪的背后看" /><br /><sub>从浪的背后看</sub></td>
    <td width="33%"><img src="docs/cut.jpg" alt="把海切开" /><br /><sub>把海切开，看浪的剖面和船底</sub></td>
  </tr>
</table>

## 只想要一片海

[`mini_sea.py`](mini_sea.py) 是一个单独的文件，装了 Blender 就能跑，不用装别的。在我的笔记本上，大约半分钟出一张图：

```bash
blender -b --factory-startup -P mini_sea.py -- out=sea.png
```

下面三张，只是命令后面加的参数不一样：

<table>
  <tr>
    <td width="33%" valign="top"><img src="docs/sea_default.jpg" alt="默认参数的海面" /><br /><sub>默认，什么都不加</sub></td>
    <td width="33%" valign="top"><img src="docs/sea_storm.jpg" alt="风暴" /><br /><sub>风暴：<code>seed=12 waves=9 wind=1.3 foam=1.3 roll=-7 haze=330</code></sub></td>
    <td width="33%" valign="top"><img src="docs/sea_calm.jpg" alt="平静一些的海面" /><br /><sub>平静一些：<code>seed=3 waves=2.2 length=60 wind=0.8 foam=0.35 roll=2 haze=1600</code></sub></td>
  </tr>
</table>

每个参数管什么，[文章第 19 节](docs/making-of.md#19-只想要一片逼真的海)里有表。它不会卷浪，也没有船，要这两样得用下面的整套代码。

## 怎么做的

1. **相机和船的运动**。在原片里跟踪船头上的点，解出手机的焦距、每一帧的朝向，再从海平线解出船的横摇和纵摇。脚本在 `measure/`。
2. **长浪**。用深水波的公式去拟合画面里水的流动，得到一组真实尺度的浪，方向、周期和高度都是解出来的。
3. **船**。全部用脚本建模，65 万个顶点，没有外部模型和贴图。甲板、锚机、栏杆、盖着帆布的炮都在 `ship/`，从零生成一遍不到十秒。帆布是布料模拟，算好的结果放在 `ship/ref/`。
4. **水**。`src/flip.py` 是在显卡上跑的 FLIP 流体（NVIDIA Warp）：0.3 米网格，最多 2040 万个粒子，船作为运动的固体放在水里，四周接上第 2 步的长浪。整片分六段跑。
5. **水面**。`src/wmesh.py` 把每一帧的水变成网格，近处一个像素一个点，再叠上短浪、泡沫和从水里透出来的光。
6. **渲染**。Blender Cycles，每帧一个 EXR。
7. **合成**。`src/comp.py` 和 `src/glass.py`：雾、飞沫、玻璃上的水流和水珠、雨刮、手机的模糊和噪点。
8. **白水**。浪尖和船头炸开的水花，轮廓和大块的明暗是照着原片逐帧 roto 的，里面的纹理、碎边和光影由程序算。没有这些 roto 表也能渲，白水就全部由模拟和程序生成：浪立起来那几秒差别很小，砸上船头那一秒会粗一些。下面这张就是不用 roto 表、直接用这个仓库渲出来的一帧，整段在 [Releases](../../releases/latest) 的 `giant_wave_procedural.mp4`。

![用这个仓库直接渲出来的一帧](docs/procedural.jpg)

## 自己跑一遍

需要一张 8 GB 显存的 NVIDIA 显卡、Blender 5.1、Python 3.13、ffmpeg。我用的是笔记本上的 RTX 4060。

```bash
pip install -r requirements.txt
export BLENDER=/path/to/blender PYTHON=python SEA_HEAVY=/big/disk/storm     # 中间文件放哪里
```

最快的验证办法是一条命令从零做出上面那一帧，建船、流体模拟、渲染、合成全走一遍，大约五分钟：

```bash
bash demo.sh        # -> out/frame_0498.png
```

Windows 上用 Git Bash 跑就行，我就是这么用的。

做整道大浪，半小时左右，硬盘留 10 GB：

```bash
# 船、碰撞体、泡沫纹理，一共一分钟左右（跑过 demo.sh 就可以跳过）
mkdir -p $SEA_HEAVY/ship $SEA_HEAVY/tex
$BLENDER -b --factory-startup -P ship/build.py
$PYTHON src/mksdf.py ship/ref/collision.npz
$PYTHON src/foamtex.py && $PYTHON src/foamtex2.py

# 流体模拟，三分钟
$PYTHON src/sim.py 435 575 $SEA_HEAVY/full/d2 .3 446

# 水面网格 + Blender，1920 宽，每帧约 10 秒
$PYTHON src/rend.py d2 446 571

# 合成成片
$PYTHON src/final.py 455 600 deliver/wave.mkv $SEA_HEAVY/r1920
```

整部片子要六段模拟（半小时，约 27 GB）和近 1200 帧渲染（约 4 小时，17 GB）：

```bash
bash src/simall.sh
for r in "a 0 338" "b 330 398" "c 392 454" "d2 446 571" "e1 726 1052" "e 1044 1300"; do $PYTHON src/rend.py $r; done
bash src/film.sh
```

想看某一帧的水从外面是什么样，或者自己做一个定格的 .blend：

```bash
$PYTHON breakdown/out_mesh.py d2 498 out/full far
$PYTHON breakdown/out_mesh.py d2 498 out/cut cut
$PYTHON src/wmesh.py 498 $SEA_HEAVY/full/d2 out/geo 960
$BLENDER -b --factory-startup -P breakdown/frozen.py -- out/frozen.blend geo=out/geo mesh=out/full/0498.npz cut=out/cut/0498.npz
```

## 文件夹

| | |
|---|---|
| `src/` | 流体、水面、渲染、合成、玻璃，成片用到的全部代码 |
| `ship/` | 建船的脚本和布料模拟 |
| `measure/` | 从原片里量东西的脚本：跟踪、相机、海平线、浪、雾、雨刮 |
| `ref/` | 量出来的数字 |
| `breakdown/` | 从船外看的镜头、解析片、定格的 .blend |
| `check/` | 拿成片和原片逐项比对的工具 |
| `sound/` | 自己做的那条音轨的脚本，44 个 CC0 录音的出处在 `sources.json` |
| `docs/` | 制作过程的文章和配图 |

原视频的版权归原作者，这里没有它的画面和声音。`measure/` 和 `check/` 里的脚本要读原片，自己有的话放到 `ref/orig.mp4`。逐帧的 roto 表也没有放进来，有原片就能用 `src/crest.py`、`src/impact.py`、`src/splash.py`、`src/patches.py`、`src/flines.py` 重新生成。

## 跑通了哪些

发布之前，这份代码在一个空文件夹里从头跑过：船、碰撞体、泡沫纹理、流体模拟、水面、Blender、合成、定格文件，出来的画面和成片用的那次模拟对得上。`mini_sea.py` 也在空文件夹里单独跑过。`measure/`、`check/`、`breakdown/film.py` 和 `sound/` 是从原工程整理过来的，只检查了语法，遇到问题请开 issue。

## 致谢

想法、方向和验收：[NeoHotaru](https://github.com/NeoHotaru)。代码、建模和渲染：[Claude Code](https://claude.com/claude-code)。

代码和模型用 [MIT 许可](LICENSE)，随便用，注明出处就好。

---

## English

A 43 second phone clip: someone stands on the bridge of a warship and films the bow through the window while a giant wave rises ahead and buries the ship.

This repository rebuilds it from nothing with Blender and a fluid solver written for it: the ship, the sea, the spray, the water on the glass, the wiper. Code and models are free to use.

**The making of** is an article in Chinese, [docs/making-of.md](docs/making-of.md). Its second half shows how to direct an AI through a job like this, with prompts to copy. The [web version](https://neohotaru.github.io/storm-wave-blender/) adds animations and sliders.

**Start here.** Get `storm_wave_frozen_0498.blend` from the [latest release](../../releases/latest) (104 MB, Blender 5.1 or newer), open it and press space. Time stands still while the camera leaves the place of the phone and goes round to the back of the wave. Scene `1_OUTSIDE` is the simulated block of sea with the ship, scene `2_PHONE` is exactly what the film renders for this frame.

**Only want a sea?** [`mini_sea.py`](mini_sea.py) is a single file that needs nothing but Blender. `blender -b --factory-startup -P mini_sea.py -- out=sea.png` makes a picture in about half a minute on my laptop. Wave height, wind, foam, haze and the rest are parameters, for example `seed=12 waves=9 wind=1.3 foam=1.3 roll=-7 haze=330` for the storm in the pictures above. It has no curling waves and no ship.

**How it works**

1. Camera and ship motion are solved from points tracked on the bow and from the horizon (`measure/`).
2. The long waves are a set of deep water waves fitted to the motion of the water in the clip.
3. The ship is modelled by script, 650,000 vertices, no outside models or textures (`ship/`).
4. The water is a FLIP simulation on the GPU with NVIDIA Warp: 0.3 m grid, up to 20.4 million particles, the ship as a moving solid, the long waves as the boundary (`src/flip.py`, `src/sim.py`).
5. `src/wmesh.py` turns every frame into a mesh with about one vertex per pixel and adds short waves, foam and the light from inside the water.
6. Blender Cycles renders it, `src/comp.py` and `src/glass.py` add mist, spray, water on the window, the wiper and the look of the phone.
7. Outline and broad light of the breaking white water are rotoscoped from the clip, its texture, edges and shading are computed. The tables are optional: without them the white water is purely procedural, as in `giant_wave_procedural.mp4` in the release. The rising wave looks nearly the same, the second in which it breaks over the bow is rougher.

**Run it.** An NVIDIA card with 8 GB, Blender 5.1, Python 3.13 and ffmpeg. `bash demo.sh` makes one frame of the film from nothing in about five minutes: it builds the ship, simulates the water, renders and composites. The commands for the whole wave (half an hour) and the whole film are in the section above.

The original clip belongs to its author and is not included, neither picture nor sound. Idea and direction by NeoHotaru, code, modelling and rendering by [Claude Code](https://claude.com/claude-code). MIT license.
