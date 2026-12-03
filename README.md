# 银行卡号识别（OpenCV 模板匹配）

基于 OpenCV 模板匹配实现的银行卡号识别脚本。程序先读取一张数字模板图（0–9 从左到右排列），再对银行卡图片中的卡号区域做定位、分组切分和逐位匹配，最终输出发卡组织类型与完整卡号。

- 语言：Python 3.8+
- 核心库：OpenCV（图像处理）、NumPy（矩阵运算）、imutils（轮廓排序 / 缩放）
- 关键算法：形态学礼帽 + Sobel 梯度 + 闭运算 + Otsu 二值化 + `TM_CCOEFF` 模板匹配
- 平台：Windows（示例路径为 `E:\CV_learming`）

---

## 一、目录结构

```text
E:\CV_learming\
├── ocr_template_match.py    # 主程序
├── myutils.py               # 工具函数（resize / sort_contours）
└── img\
    ├── card.png             # 待识别的银行卡图片（-i）
    └── tmp.png              # 数字模板图片，0–9 从左到右排列（-t）
```

---

## 二、环境依赖

| 依赖 | 说明 |
| --- | --- |
| Python 3.8+ | 运行环境 |
| opencv-python | 图像读取、形态学、轮廓、模板匹配 |
| numpy | 数组与梯度归一化计算 |
| imutils | 轮廓排序、按宽度等比缩放 |

安装命令：

```powershell
pip install opencv-python numpy imutils
```

验证 imutils 是否安装成功：

```powershell
python -c "import imutils; print(imutils.__version__)"
```

---

## 三、启动命令

在项目根目录（`E:\CV_learming`）下执行：

```powershell
python ocr_template_match.py -i img/card.png -t img/tmp.png
```

### 参数说明

| 参数 | 长参数 | 含义 | 示例 |
| --- | --- | --- | --- |
| `-i` | `--image` | 待识别的银行卡图片路径 | `img/card.png` |
| `-t` | `--template` | 数字模板图片路径（0–9 从左到右排列） | `img/tmp.png` |

> ⚠️ 注意：`-i` 是银行卡图，`-t` 是模板图，不要传反。两个参数都是必填项（`required=True`）。

---

## 四、模板图片要求

模板图 `tmp.png` 需要满足：

1. 只包含数字 0–9，从左到右依次排列；
2. 数字为深色、背景为浅色（程序用固定阈值 `10` 做反二值化，数字变成白色前景）；
3. 数字之间有明显间隔，便于轮廓分割成 10 个独立外轮廓。

程序会按从左到右的顺序把轮廓依次映射为 `0, 1, 2, …, 9`，因此**模板图的顺序必须正确**，否则识别结果会整体错位。

---

## 五、程序运行流程

```mermaid
flowchart TD
    A[读取模板图 tmp.png] --> B[灰度化 → 反二值化 阈值 10]
    B --> C[findContours 提取数字外轮廓]
    C --> D[按 x 坐标从左到右排序]
    D --> E[逐个裁 ROI → 缩放到 57×88 → 存入 digits 字典]
    E --> F[读取银行卡图 card.png]
    F --> G[等比缩放到宽度 300]
    G --> H[灰度化 → 礼帽操作 9×3 核]
    H --> I[Sobel 求 x 方向梯度并归一化到 0–255]
    I --> J[闭操作 9×3 核 → Otsu 二值化]
    J --> K[提取候选区域轮廓]
    K --> L[按宽高比 2.5–4.0、宽 40–55、高 10–20 筛出 4 组卡号区域]
    L --> M[每组外扩 5 像素裁剪 → Otsu 二值化]
    M --> N[提取组内单个数字轮廓并从左到右排序]
    N --> O[逐个 ROI 缩放到 57×88 与 10 个模板做 TM_CCOEFF 匹配]
    O --> P[取最高分对应的模板下标作为该位数字]
    P --> Q[拼接卡号 → 按首位映射发卡组织 → 标注输出]
```

### 详细步骤

1. **模板处理**：读取模板图 → 灰度化 → `THRESH_BINARY_INV`（阈值 10）反二值化 → 提取外轮廓 → 按从左到右排序。
2. **构建模板库**：每个数字按 `boundingRect` 裁剪，统一 `resize` 到 `(57, 88)`（宽 57、高 88），以 `0–9` 为键存入字典 `digits`。
3. **银行卡预处理**：读取银行卡图 → 等比缩放到宽度 300 → 灰度化。
4. **突出卡号区域**：礼帽操作（`MORPH_TOPHAT`，9×3 矩形核）突出比背景亮的笔画 → Sobel 求 x 方向梯度 → 归一化到 `uint8`。
5. **连块与二值化**：闭操作（`MORPH_CLOSE`，9×3 核）把相邻数字连成块 → Otsu 二值化。
6. **定位卡号组**：提取轮廓，按宽高比与尺寸筛选出 4 组卡号区域，并按 x 坐标从左到右排序。
7. **逐组切分数字**：每组四周外扩 5 像素裁剪 → Otsu 二值化 → 提取组内数字轮廓 → 按从左到右排序。
8. **模板匹配**：每个数字 ROI 缩放到 `(57, 88)`，与 10 个模板逐一做 `cv2.TM_CCOEFF` 匹配，取最大相关系数对应的下标作为识别结果。
9. **输出**：拼接 16 位卡号，按首位数字查表得到发卡组织，并在原图上画框、写识别结果。

### 发卡组织映射表

| 首位数字 | 类型 |
| --- | --- |
| 3 | AmericanExpress |
| 4 | Visa |
| 5 | Mastercard |
| 6 | Discover Card |

---

## 六、输出说明

终端会打印：

```text
信用卡类型：Visa
信用卡号码#：4xxxxxxxxxxxxxxx
```

同时依次弹出窗口显示：

原图 → 灰度图 → 礼帽图 → 梯度图 → 二值化图 → 每一组卡号区域 → 每个数字 ROI → 最终标注结果。

> 窗口弹出后按任意键继续，关闭当前窗口后才会弹出下一个窗口。窗口较多，调试时可先把 `cv_show` 里的 `cv2.imshow` 注释掉。

---

## 七、常见问题

### 1. `can't open file 'xxx.py': [Errno 2] No such file or directory`

当前目录下没有该脚本。先 `cd` 到脚本所在目录：

```powershell
cd E:\CV_learming
python ocr_template_match.py -i img/card.png -t img/tmp.png
```

### 2. `ModuleNotFoundError: No module named 'imutils'`

当前 Python 环境未安装 imutils：

```powershell
pip install imutils
```

### 3. `ModuleNotFoundError: No module named 'myutils'`

`myutils.py` 不在脚本同目录下，或文件名拼写不一致。确认 `ocr_template_match.py` 和 `myutils.py` 在同一目录。

### 4. 图片读取失败 / 结果为 `None`

检查路径是否正确、文件名是否含中文或空格。程序对读取失败做了显式检查，会抛出 `FileNotFoundError`。路径含空格时用引号包裹：

```powershell
python ocr_template_match.py -i "img/my card.png" -t "img/tmp.png"
```

### 5. `findContours` 返回值数量不匹配

OpenCV 4 只返回 2 个值，OpenCV 3 返回 3 个值。本代码已用 `cv2.findContours(...)[-2]` 兼容两种版本。

### 6. 识别结果错位或错误

按以下顺序排查：

1. 模板图数字顺序是否为 `0–9`（顺序错 → 整体错位）；
2. 终端打印的“模板内数字轮廓数量”是否为 10（不是 10 → 模板有粘连、噪点或缺字）；
3. 卡号区域是否被完整框出（检查“all contours”窗口里是否为 4 个横向长条）；
4. 原图分辨率是否过低。

### 7. `KeyError: 'x'`（首位数字不在映射表）

当卡号首位不是 `3/4/5/6` 时，`First_NUMBER` 字典查不到对应键会直接报错。这通常意味着卡号识别错误，或该卡组织未收录。可以先把打印改成 `First_NUMBER.get(output[0], "Unknown")` 便于定位。

### 8. 卡号区域一组都没筛出来

当前筛选条件是**硬编码且依赖“银行卡缩放到宽度 300”**：`2.5 < 宽高比 < 4.0`、`40 < 宽 < 55`、`10 < 高 < 20`。如果你修改了 `myutils.resize(image, width=300)` 中的宽度，必须同步按比例调整这三个范围，否则会一组都匹配不到。

---

## 八、快速开始

```powershell
# 1. 进入项目目录
cd E:\CV_learning

# 2. 安装依赖
pip install opencv-python numpy imutils

# 3. 运行
python ocr_template_match.py -i img/card.png -t img/tmp.png
```

---

## 附：可调参数速查

| 位置 | 参数 | 当前值 | 作用 / 调整建议 |
| --- | --- | --- | --- |
| 文件头 | `resizeY` / `resizeX` | `57` / `88` | 模板与待测数字的统一尺寸（宽 / 高），两侧必须一致 |
| `Color2Gray2Binary_inv` | 反二值化阈值 | `10` | 模板背景不够干净时调高；数字太浅时调低 |
| 初始化卷积核 | `rectKernel` | `(9, 3)` | 礼帽与闭操作的矩形核，横向拉长以贴合卡号行 |
| 初始化卷积核 | `sqKernel` | `(5, 5)` | 已定义但当前流程未使用，可忽略或用于后续细化 |
| 卡号组筛选 | 宽高比 | `2.5 ~ 4.0` | 卡号行是横向长条，偏离此范围会被过滤 |
| 卡号组筛选 | 宽度 / 高度 | `40~55` / `10~20` | 仅在输入图宽度为 300 时成立 |
| 组裁剪 | 外扩像素 | `5` | 防止数字边缘被切断，数字贴边时可加大 |
| 匹配阶段 | 匹配方法 | `TM_CCOEFF` | 取最大相关系数；对光照更敏感可换 `TM_CCOEFF_NORMED` |
| `myutils.resize` | 银行卡缩放宽度 | `300` | 改宽度需同步调整上面的筛选范围 |

---

## 已知局限

- 卡号区域依赖固定尺寸阈值，只对“银行卡缩放到宽度 300”的设定有效，换分辨率需重新标定。
- 组内数字轮廓未按尺寸过滤，卡片上的噪点可能被当成一位数字，导致某组位数多于 4。
- 模板匹配对字体、倾斜、光照变化敏感，凸印字体与非标准排版可能识别失败。
- 只支持首位为 `3/4/5/6` 的卡组织映射。

> AI生成
