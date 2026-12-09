---
title: 经典游戏 2048 的网页实现 - GitHub 开源项目推荐
published: 2026-03-11
description: "从键盘输入、棋盘合并和 DOM 渲染拆解 Ania Kubow 的 2048 示例，并给出按标准规则重构的测试用例。"
image: ""
tags: ["游戏开发", "JavaScript", "开源项目", "2048", "GitHub", "HTML5"]
category: 技术分享
draft: false
---


按左键之前，先在纸上摆四个格子：**2、2、4、空**。左边两个 2 合成 4，眼前又出现两个相邻的 4。这一次按键能拿到 8 吗？

答案是 **4、4、空、空，得 4 分**。刚合出来的方块，要到下一回合才能再次合并。2048 的画面只有 16 格，但想把一次按键写对，就得知道这一回合从哪边开始处理、哪些方块已经用过，以及什么时候可以补新块。

<span id="先玩一局再沿着一次按键读代码"></span>

## 一、先玩一局，再沿着一次按键读代码

点进棋盘，用方向键移动。嵌入版监听键盘；手机上可以直接读下面的棋盘图解。需要单独窗口时，可以[打开本站试玩](/games/2048/index.html)。

<iframe title="2048 网页试玩（键盘方向键）" src="/games/2048/index.html" width="100%" height="600" frameborder="0" style="border-radius: 8px;"></iframe>

这个版本来自 Ania Kubow 的网页教学项目。页面创建 16 个 `div`，每个格子的数字直接保存在 DOM 里。浏览器收到 `keydown` 时，`control(e)` 读 `e.key`；左键进入 `keyLeft()`，顺序是 `moveLeft() → combineRow() → moveLeft() → generate()`。第一次移动挤掉空格，合并后留下新的空位，第二次移动把它们填上。最后一次调用负责生成新块。颜色由格子的 `data-value` 属性交给 CSS 处理。[本站 app.js](/games/2048/app.js) · [Ania Kubow 的教学项目](https://github.com/kubowania/2048)

用 **2、空、2、4** 推一次，比盯着整盘的坐标更容易看清发生了什么。

![向左滑动，去掉空格，消耗头两个 2，产出 4 后只剩原来的 4 待处理](/images/2048-guide/merge.svg)

注意第三步。决定能否再次合并时，要问「输入里还剩哪几块」。如果回头扫描已经产出的 4，就会把一次按键走成两回合。

## 二、把滑动规则写成棋盘运算

<span id="写一个可以单独试的合并函数"></span>

### 2.1 写一个可以单独试的合并函数

下面写标准规则的**一行计算**。输入约定是「要靠近的边在数组左端」，空格记为 0。把函数粘进浏览器控制台或 Node.js 就能运行，不需要页面，也不产生随机方块。本站上面的试玩仍使用教学版代码。

~~~js
function slide(line) {
  const tiles = line.filter(value => value !== 0);
  const result = [];
  let gained = 0;
  for (let i = 0; i < tiles.length;) {
    const current = tiles[i];
    if (tiles[i + 1] === current) {
      result.push(current * 2);
      gained += current * 2;
      i += 2;
    } else {
      result.push(current);
      i++;
    }
  }
  while (result.length < line.length) result.push(0);
  const changed = result.some((value, i) => value !== line[i]);
  return { result, gained, changed };
}

console.log(slide([2, 0, 2, 4]));
// { result: [4, 4, 0, 0], gained: 4, changed: true }
~~~

当两块相等，`i += 2` 消耗这两块，合出来的值只写进输出数组。下一轮从**下一块还没有参与合并的输入**开始。这条规则也解决了三个 2 的歧义。向左滑，先配左边两个，结果是 `[4, 2, 0, 0]`；向右滑，就先配右边两个，结果是 `[0, 0, 2, 4]`。

为何还要返回 `changed`？把 `[0, 2, 0, 0]` 向左滑，得分是 0，但方块移动了，本回合应该补一块。换成 `[2, 0, 0, 0]`，向左已经推不动，得分同样是 0，这回不该补。**根据棋盘是否变化来出块，只看得分会漏掉普通移动。**

<span id="一份函数处理四个方向"></span>

### 2.2 一份函数处理四个方向

把左上角编为 0，从左到右、从上到下编号到 15。处理一条线时，先按朝向依次读四个格子，把它们交给 `slide`，再按原来的索引顺序写回。下面每组索引只是一行或一列；整盘一次操作要处理四组。

| 按键 | 取哪条线举例 | 读取与写回的索引 |
| --- | --- | --- |
| 左 | 顶行，靠左的格子先处理 | 0、1、2、3 |
| 右 | 顶行，靠右的格子先处理 | 3、2、1、0 |
| 上 | 左列，靠上的格子先处理 | 0、4、8、12 |
| 下 | 左列，靠下的格子先处理 | 12、8、4、0 |

对四条线的 `gained` 求和，得到这回合的得分。只要有一条线的 `changed` 为真，就从**更新之后**的空格里随机选一格补块。原版按 90% 和 10% 的概率分别补 2 和 4。最后判断还有没有下一步：有空格，或有一对水平、垂直相邻的同值块，都还可以走。在整盘塞满时，只要逐格检查右侧、下侧邻居，就能把每一对相邻格查一遍。[原版的移动、出块和结束判定](https://github.com/gabrielecirulli/2048/blob/master/js/game_manager.js)

<span id="拿三个局面对照本站演示"></span>

## 三、拿三个局面对照本站演示

| 摆出的局面 | 标准规则 | 从本站代码能看到什么 |
| --- | --- | --- |
| 顶行最右是 2，下一行最左也是 2，两行都已填满且行内没有相邻同值块 | 两块分属两行，按左键不能相互合并 | `combineRow()` 从索引 0 扫到 14，索引 3 和 4 也被当作邻居 |
| 整盘只有左上角一个 2，按左键 | 棋盘没变，空位数仍是 15 | `keyLeft()` 在最后直接调用 `generate()`，会补一个 2 |
| 最后一个空位刚被填满，顶行仍有相邻的两个 4 | 下一步可以把两个 4 合成 8 | `checkForGameOver()` 只统计空位，会在这一步提前判负 |

这些差异能直接变成测试。先把下面几行接在 `slide` 后面运行。再把输入方向换成向右，检查自己是不是从正确的一端开始配对。

~~~js
for (const [input, expected, score, changed] of [
  [[2, 2, 4, 0], [4, 4, 0, 0], 4, true],
  [[2, 2, 2, 2], [4, 4, 0, 0], 8, true],
  [[0, 2, 0, 0], [2, 0, 0, 0], 0, true],
  [[2, 0, 0, 0], [2, 0, 0, 0], 0, false],
]) {
  const step = slide(input);
  console.assert(String(step.result) === String(expected)
    && step.gained === score && step.changed === changed, input);
}
~~~

要自己写一版，可以先把四条线移动后的结果放回 16 元素数组，用固定局面测通方向和边界，再让 DOM 根据数组刷新。随后加触摸操作也只需把滑动手势转成同样的四个方向。要读教学版，下载项目后打开 `index.html`，按上面的调用顺序从 `app.js` 跟一次即可。[教学项目与运行文件](https://github.com/kubowania/2048)
