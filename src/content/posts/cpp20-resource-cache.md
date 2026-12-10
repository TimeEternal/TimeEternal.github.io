---
title: "写给 C 程序员的 C++20 资源缓存入门：从 4 字节看懂所有权"
published: 2026-12-08
updated: 2026-12-10
description: "只用一格缓存和两枚各占 4 字节的图标，逐行看懂指针、所有权和缓存淘汰。跟着例程验证 A 在用时 B 怎么照常显示，再用原版 ResourceCache 练习硬预算与并发。"
tags: [C++, C++20, 资源管理, 缓存, 并发]
category: "技术教程"
draft: false
image: ""
---

背包正在画药水图标 A。玩家点开装备详情，又要画一把剑 B。为了能在纸上算清楚，我们把两张图都缩到一个 RGBA 像素：红、绿、蓝、透明度各占 1 字节，**每张图共 4 字节**。给缓存一个格子，恰好能留住一张图。

现在格子里是 A，背包还拿着它。B 能显示吗？**能。加载器照常准备 B 的 4 字节，直接交给详情页。格子里继续留 A。** 此刻程序里有 A 和 B 两份像素，共 8 字节；缓存自己只留了 A，仍是 4 字节。关掉详情页，如果没人再拿着 B，它的 4 字节就释放了。

要读懂这几步，只需反复问两件事：**按名字还能在缓存里找到谁？谁还拿着能让这块内存活下去的句柄？** 前三章用 C 指针和一格缓存把这个过程跑通。第四章再改一个条件：假如设备给这组图标的像素也只留了 4 字节，原版 `ResourceCache` 又会在哪里拦住 B？

<span id="二从-c-指针到-c-句柄两个窗口怎样共用一张图"></span>

## 一、指针、借用和所有权

<span id="从-c-的两行赋值说起"></span>

<span id="21-复制地址之后谁负责让像素活着"></span>

### 1.1 从 C 的两行赋值说起

先假设程序已经为 A 分配了一块内存，分配成功。读下面这段 C 代码，先数一件事：有几个指针变量？它们背后有几块像素内存？

~~~c
unsigned char *slot = malloc(4);
if (slot == NULL) return;          // 假设这段代码在 void 函数里
slot[0] = 42;
unsigned char *player = slot;      // 背包保存首地址
~~~

`slot[0] = 42` 写入一个字节。`player = slot` 只复制地址。此时有两个指针变量，背后只有一块内存。若接着调用 `free(slot)`，即使再把 `slot` 设成 `NULL`，也不能继续通过 `player[0]` 读取原来的像素。C 不会替你找到所有存过这个地址的变量并把它们一起清空。

另一种方案是给玩家分配自己的 4 字节再 `memcpy`。这样各管各的，读写互不影响，代价是每多一份独立副本就要多一块内存。我们想让背包与缓存复用同一张图，而且两边可以在不同时间关掉。这需要给「保住这张图」和「读一下这张图」各定一条规则。

<span id="一个人管内存再把它交给另一个人"></span>

<span id="23-什么时候用-unique_ptrweak_ptr-和-move"></span>

### 1.2 一个人管内存，再把它交给另一个人

C 里可以约定「创建者负责 `free`」。C++ 可以把这个约定写进局部变量的类型。先用一个值为 42 的整数看所有权怎样转交。后面数的是像素的四个分量，与这台机器上 `int` 的大小无关。

~~~cpp
auto a = std::make_unique<int>(42);
int* view = a.get();
auto b = std::move(a);
*view = 43;       // b 仍保着同一个整数，写入后 *b 也是 43
b.reset();        // 此处销毁整数；从这里起不能再解引用 view
~~~

这里的 `std::` 表示到 C++ 标准库里找这个名字。下文说的“构造”就是把一个新对象初始化好，“析构”是对象寿命结束时自动执行的收尾。局部变量通常在它所在的那对花括号结束时析构。

逐行读。第一行的 `auto` 让编译器从右边推断出 `a` 是 `std::unique_ptr<int>`。它承担释放这个整数的责任。第二行的 `get()` 给你一个普通的 `int*`。这里 **a 是所有者，view 借来访问整数**。第三行用 `a` 移动构造 `b`，接手后 `a` 变空。整数仍在原地址。最后一行 `reset()` 让 `b` 放下它。如果去掉这行，局部变量 `b` 离开作用域时也会自动释放它。若写成 `auto b = a;`，编译器会报错，因为 `unique_ptr` 禁止复制。

<span id="如果只写一行-stdmove到底交给谁了"></span>

#### 1.2.1 如果只写一行 std::move，到底交给谁了？

先看两段参数一模一样的函数。假设你已经有上面那种独占指针 `a`，每次调用都从一个新建、非空的 `a` 开始。

~~~cpp
void look(std::unique_ptr<int>&& p) {
    int value = *p;              // 读到 42
    (void)value;
}

void take(std::unique_ptr<int>&& p) {
    auto mine = std::move(p);    // 这一行构造了接手的 mine
}                                // mine 离开作用域，整数释放
~~~

![同一个独占指针传入 look 和 take 后，分别由哪个变量持有原地址](/images/cpp20-resource-cache-revised/move.svg)

调用 `look(std::move(a))` 时，`p` 是外面那个指针变量 `a` 的**别名**。给同一个变量多取个名字，没有构造第二个指针。函数读完返回，`a` 仍能读到 42。即使你在函数里单独写 `std::move(p);`，这条表达式的结果也随即被丢掉，所有权照旧。

调用 `take(std::move(a))` 时，开头完全一样。变化发生在函数体内的 `auto mine = std::move(p);`。独占指针的移动构造函数把指向整数的指针交给 `mine`，并清空来源 `p`。由于 `p` 就是 `a`，回到调用方，`a` 也是空的。读这种代码时，可以直接问：**哪一行创建或赋值了那个接手的对象？**

**为什么类型里有两个 &？** 在上述具体类型后面，`&&` 是 C++ 的右值引用符号。函数可以用它接住临时的独占指针，也可以接住调用者显式写成 `std::move(a)` 的指针。对比一下整数：

~~~cpp
int n = 20;
int& r = n;          // r 是已有变量 n 的别名
// int& bad = 20;    // 编译失败：可写左值引用不能这样绑定临时整数
int&& c = 20;        // 临时整数绑定到局部引用，本例中活到 c 的作用域结束
c = 30;              // 有了名字 c，就能通过这个名字修改该整数
int& alias = c;      // 同一个整数现在又多了一个别名
~~~

`int&&&` 不能直接作为类型来写。读这个例子暂时只需分清两件事：声明里的 `&&` 决定引用可以怎样绑定，之后写出名字 `c` 就能指明那个对象。`const int&` 也能绑定临时整数，只能经此引用读取。对整数做移动赋值仍是赋一个整数值；「移动后来源为空」是这里智能指针的行为。

<span id="两个人都能决定我还要用"></span>

### 1.3 两个人都能决定「我还要用」

现在回到背包。只用一个独占指针很别扭：交给缓存，背包就要依赖缓存肯留下 A；交给背包，缓存又没法独立保住它等下次命中。换成 `shared_ptr`，双方可以各拿一份**强句柄**。句柄是一个能复制、能放下的变量，每一份都能保证它指向的对象活着。

~~~cpp
auto entry = std::make_shared<int>(42);   // 缓存持有，1 份
auto player = entry;                      // 背包也持有，2 份
std::weak_ptr<int> watch = player;        // 预览窗口只观察，仍是 2 份
player.reset();                           // 背包放手，还剩 entry
if (auto keep = watch.lock()) {           // 成功取得一份强句柄，回到 2
    int pixel = *keep;
    (void)pixel;
}                                         // keep 放手，回到 1
entry.reset();                            // 最后一份强句柄放手，整数销毁
auto gone = watch.lock();                 // 空指针：此时已经拿不到原对象
~~~

复制 `player` 时，库会更新同一组所有者共享的计数信息。计数从 1 变 2，整数还是原来那一个。最后一个强句柄消失时，对象才销毁。`watch` 是弱指针，保存了以后再次查验的能力。比如图标预览窗口关掉后，历史记录里可以只留一个弱指针，下次打开先 `lock()`，成功就读，失败再决定是否重新加载。把 `lock()` 的结果保存在局部变量里，直到这次读取结束；单独查一次 `expired()` 无法保证下一刻对象仍活着。即使弱指针仍在，对象销毁后，剩下的控制信息也不能用来读像素。

某个模块可以独自决定资源何时销毁，用 `unique_ptr`。缓存、玩家都要独立保证资源寿命，用 `shared_ptr`。历史记录可以接受对象已经消失，用 `weak_ptr`。正在执行的绘制函数只想读几个字节，调用它的人能保证内存活到函数返回，那就让它借用数据。下面看最后一种在练习中怎么写。

<span id="跑一次真正的-get认清谁借谁的字节"></span>

## 二、跑一次真正的 get，认清谁借谁的字节

<span id="一先写下界面想要的接口"></span>
<span id="11-打开角色详情要的是一张能用的头像"></span>

### 2.1 缓存第一次取 A，背包拿到什么？

[下载单文件例程 cache_walkthrough.cpp](/downloads/cache_walkthrough.cpp)。打开 `follow_resident_budget()`，先看它的小加载器。输入名字 `"A"`，它就生成首字节为 42 的四字节数组。输入 `"B"`，首字节换成 66，并给 `loads_b` 加一。用内存填充模拟读图，是为了直接看出**读的是谁、加载了几次**。

为了看清返回值，先在纸上把例程取 A 的动作拆成三行。假设缓存刚创建，格子是空的。

~~~cpp
auto result = cache.get("A");
auto player = result.asset;
auto pixels = player->bytes();
~~~

| 变量 | 用 C 的经验怎样理解 | 它能让 A 继续活着吗？ |
| --- | --- | --- |
| `result.asset` | 随返回值拿到的 `shared_ptr<const Asset>` | 能，它持有 A |
| `player` | 背包复制了一份强句柄，指向同一个 A | 能，多复制一个句柄，像素仍只有 4 字节 |
| `pixels` | `span<const std::byte>`，相当于“只读首地址 + 元素数” | 不能，它只借读像素 |

`player->bytes()` 中的 `->` 和 C 里一样，通过指针式对象访问成员。可用 `std::to_integer<int>(pixels[0])` 查看第一个字节，结果是 42。例程把前两行合成 `auto player = cache.get("A").asset;`。直接从临时返回值接过句柄后，这一行结束时剩两份强句柄，一份在缓存格子里，一份在背包的 `player` 里。对比上面拆开的写法，只要具名变量 `result` 还在且没有放下 `asset`，它就多保住 A 一份。

<span id="22-句柄可以跨帧保存像素视图要跟着所有者用"></span>

### 2.2 为什么背包存句柄，绘制函数只借像素？

~~~cpp
auto player = cache.get("A").asset;
{
    auto pixels = player->bytes();
    // 绘制函数在这次调用里读取 pixels[0] 到 pixels[3]
}   // pixels 离开作用域，背包仍保住 A
~~~

假设绘制函数用完就返回，这个 `span` 足够了。如果要到下一帧才读，就让背包成员持有 `player`，下一帧再取 `bytes()`。如果交给稍后执行的上传任务，也要让任务持有句柄，直到它读完，或者先把字节复制到任务自己的缓冲区。

有一种错误写法，在缓存尚有空间时尤其难发现：

~~~cpp
auto borrowed = cache.get("B").asset->bytes();  // 假设 A 在用，B 只能旁路
// borrowed.size() 仍是 4，这里再读 borrowed[0] 已经悬空
~~~

为什么恰好在这个分号出问题？`get` 把 B 交给了临时返回值。`bytes()` 只给出视图。分号处临时返回值析构，缓存又没留 B，最后一份强句柄就此消失。`size()` 只是创建视图时记下的长度。要修好，先用一个变量接住 `cache.get("B").asset`，再从这个变量借像素。

<span id="四看实现先满足这次请求再决定留下什么"></span>
<span id="三用两种预算推演缓存淘汰"></span>

## 三、先备好 B，再决定是否缓存

<span id="12-一次请求有四种可观察的结果"></span>
<span id="三缓存满了第-17-张图怎样显示"></span>
<span id="31-先分清缓存保留量和当前活着的像素量"></span>
<span id="32-从打开图鉴到关闭详情一步步算"></span>
<span id="42-没有空间时怎样挑出能回收的条目"></span>

### 3.1 缓存只有 4 字节，A 在用时怎样把 B 交给详情页？

这一节限制**缓存愿意长期留下的像素字节**。我们为图标选择一个简单策略：背包还拿着 A 时，缓存保留它的名字，好让别的窗口也能命中同一份 A。新来的 B 留不下，就先给需要它的详情页。这叫**旁路**（bypass）。代码里作出决定的地方只有几行：

~~~cpp
if (resident_ && resident_->key() == key) {
    return {Source::hit, resident_};
}
auto incoming = std::make_shared<const Asset>(ledger_, key, load_(key));
if (resident_ && resident_.use_count() > 1) {
    return {Source::bypass, std::move(incoming)};
}
resident_ = incoming;
return {Source::resident, std::move(incoming)};
~~~

`resident_` 就是格子里的那份强句柄。第一段命中就直接返回，加载器不运行。未命中才调用 `load_(key)` 备好新图。在这个**单线程**例程里，格子里有 A 且 `use_count() > 1`，说明至少还有一份强句柄在外面。此时第二个 `return` 把已经备好的 B 交给调用方。若 A 只剩缓存这一份，程序走到 `resident_ = incoming`，格子换成 B。若加载器本身抛出异常，代码还没改动格子，A 仍然可用。

![背包保留 A、详情取得旁路 B，关闭详情并重取后两本字节账的变化](/images/cpp20-resource-cache-revised/bypass.svg)

把每一步停在**语句执行完**的位置。右边两列分别对应 `cached_bytes()` 和 `live_bytes()`。两个数字都只算已构造图标的像素，指针、对象头和加载器自己的临时变量另计。

| 做完这件事 | 缓存格子里是谁 | 界面手里是谁 | 缓存留下 | 活着的像素 |
| --- | --- | --- | ---: | ---: |
| 背包取 A，保存 `player` | A | 背包拿 A | 4 字节 | 4 字节 |
| 详情第一次取 B，拿到 `bypass` | A | 背包拿 A，详情拿 B | 4 字节 | 8 字节 |
| 关详情，`first_b.asset.reset()` | A | 背包拿 A | 4 字节 | 4 字节 |
| 关背包，`player.reset()` | A，可以被淘汰 | 无 | 4 字节 | 4 字节 |
| 再开详情，再次取 B，拿到 `resident` | B，替换了 A | 详情拿 B | 4 字节 | 4 字节 |
| 又有窗口取 B，拿到 `hit` | B | 两个窗口共用 B | 4 字节 | 4 字节 |

**为什么第二次还要加载 B？** 第一次交付后，格子里一直是 A。关详情时 B 的最后一个强句柄消失了。再次打开详情只能重新加载 B；这次 A 已可淘汰，B 才进了格子。例程最后检查 `loads_b == 2`，并比较最后两个 B 句柄指向同一个对象。表里最后几行都是操作完成后的读数，加载新 B 到换下旧 A 之间，两块像素会短暂同时存在。

[亲手操作 4 字节缓存实验](/downloads/cache-budget-lab.html)。默认实验已经让背包持有 A。依次点「打开详情 B」「关闭详情 B」「放下 A 句柄」「打开详情 B」。先猜下一行的两个数字，再点按钮。尤其留意释放 A 那一步：**背包放手只改变谁持有 A，真正换掉 A 的是下一次请求。**

也有缓存会立即把仍在用的 A 从索引移除，换入 B。只要背包保存的是强句柄，它照样能画 A。代价是别的窗口再按名字找 A 时，可能又加载一份。是否保留在用项取决于应用希望复用哪些资源。

<span id="把预算加到-8为什么第三张图挤掉的是-b"></span>

<span id="33-为什么不直接把最旧的头像从表里删掉"></span>
<span id="41-命中路径只做两件事"></span>

### 3.2 把预算加到 8：为什么第三张图挤掉的是 B？

换一张纸，把驻留格子扩成两格。预算 8 字节，A、B、C 各占 4。每次取到资源就当场用完，**不把返回的句柄存在变量里**。这句话改变了实验条件。上一节里光是背包的一份 `player`，就足以改变谁能被淘汰。

按顺序访问 **A → B → A → C**。前两次刚好装满，第三次再拿 A 时，它已在缓存里，加载器不会再跑。第四次要给 C 腾位置，A 和 B 选谁？可以挑距离上一次使用最久的 B。这个规则叫 LRU（Least Recently Used，最近最少使用）。

![4 次访问后的链表，最近使用在左；第三次命中 A，第四次从右端淘汰 B](/images/cpp20-resource-cache-revised/lru.svg)

单格缓存直接比较名字即可。多格版本要能快速查名字，还要能找出最久没用的图。原版 `resource_cache.hpp` 把三个问题交给三个容器。拿着名字找 A，用 `unordered_map` 从键找链表节点，平均常数时间。记住访问先后，用 `list<Entry>`，最近使用的在队头。命中时，`lru_.splice(lru_.begin(), lru_, entry);` 把现有节点移到最前；哈希表里存的迭代器仍指向这个节点，既不用复制资源，也不用重写索引。像素本身放在 `Resource` 里的 `vector<std::byte>`，元素连续，加载器可以一次借出整段。哈希表存的是**节点的位置**，所以不会给 A 再添一份强句柄。

[在交互实验中切到「LRU 顺序 · 8 B」](/downloads/cache-budget-lab.html)，按 A、B、A、C 操作。最后从队首到队尾是 C、A。LRU 决定先看哪一项，本例的持有策略再决定能否换走它。有窗口拿着队尾 B 时，就跳过 B 找下一个闲置项。如果两张都在用，按第 3.1 节的普通缓存策略，C 依然可以直接交付。下面才把规则换成全体载荷都受限制。

<span id="资源正在加载4-字节该记在谁头上"></span>

<span id="52-真正需要卡住总内存的时候"></span>

## 四、资源正在加载，4 字节该记在谁头上？

前三章限制的是缓存格子。现在换个需求：假设设备只给这组资源 **4 字节的总载荷额度**，连加载中和只被界面拿着的图也要算。A 用掉 4，再加载 B 就会达到 8。要兑现这条硬上限，加载器必须先取得额度。这正是原版多线程 `ResourceCache` 实现的策略。

| 背包仍握着 A 时，请求 4 字节的 B | 第 3.1 节普通驻留缓存 | 原版硬预算缓存 |
| --- | --- | --- |
| 限制哪笔账 | 缓存自己保留的像素 | 该缓存所有已登记的载荷，含正在加载的部分 |
| 会运行 B 的加载器吗？ | 会，填完直接交付 | 不会，分配前已没有额度 |
| 调用方拿到什么？ | `bypass` 和一份可读的 B | `budget_exhausted` 和空句柄 |

只关心普通应用缓存的话，到这里已经可以去第六章运行单文件。想知道如何连加载时的峰值也限制在**逻辑载荷预算**里，下面打开原版工程。

### 4.1 用原版 ResourceCache 读出同一个像素

[下载练习源码](/downloads/cpp20-resource-cache-source.zip)，解压。缓存实现在 `resource_cache.hpp`。把下面的完整程序保存到与 `resource_cache.hpp` 同一目录，命名为 `first_pixel.cpp`。这里的 A 是代码里的小写键 `"a"`，用四个相同的值填充只是为了方便核对。

~~~cpp
#include "resource_cache.hpp"
#include <iostream>

void fill42(std::span<std::byte> out, std::stop_token) {
    for (auto& value : out) {
        value = std::byte{42};
    }
}

int main() {
    ResourceCache cache(4);
    auto result = cache.get("a", 4, {}, fill42);
    if (result.status != ResourceCache::Status::ready) {
        return 1;
    }

    auto data = result.resource->bytes();
    std::cout << "size=" << data.size()
              << " first=" << std::to_integer<int>(data[0])
              << " used=" << cache.used_bytes() << '\n';
}
~~~

在已配置 MSVC 的开发者命令行里执行 `cl /std:c++20 /EHsc /utf-8 first_pixel.cpp`，再运行 `.\first_pixel.exe`。使用配有 C++20 标准库的 GCC 时，可执行 `g++ -std=c++20 -pthread first_pixel.cpp -o first_pixel`，再运行 `./first_pixel`。应看到：

~~~text
size=4 first=42 used=4
~~~

`cache.get("a", 4, {}, fill42)` 逐个参数读：找名字 `"a"`；需要 4 字节；`{}` 创建默认停止令牌，这次没人会通过它要求取消；找不到 A 时，调用 `fill42`。缓存先分配缓冲区，加载器负责把内容写进去。`std::byte` 表示原始字节，打印数值时用 `std::to_integer<int>` 转一下。`for (auto& value : out)` 中的 `&` 让 `value` 成为当前元素的别名。删掉 `&`，循环就只会给每个元素的副本赋值。

![写入期间 out 从临时资源借字节；返回后缓存和调用方共享同一个资源，data 从它借读](/images/cpp20-resource-cache-revised/borrow.svg)

**写入时谁借谁？** 想象一个 C 函数 `fill(unsigned char *p, size_t n)`。`std::span<std::byte> out` 把「起始位置 + 元素个数」放在一个值里。字节归资源内部的 `vector<std::byte>` 管，`get()` 内部的强句柄保住资源，`fill42` 借来写。在此次回调返回前写完。把 `out` 存进全局变量留到下一帧再写，会破坏加载完成后的只读约定，也可能访问已经释放的内存。

**返回后谁借谁？** 源码中 `using Handle = std::shared_ptr<const Resource>;` 给只读强句柄起了个短名字。下面三个定义节选自头文件。读 `Result` 时先看状态，再读旁边的句柄；`->` 和 C 一样，通过指针式对象访问成员。

~~~cpp
using Handle = std::shared_ptr<const Resource>;
enum class Status { ready, cancelled, budget_exhausted };
struct Result {
    Status status;
    Handle resource;
};
~~~

缓存链表里的 `Entry::resource` 和上面程序里的 `result.resource` 各持一份 `Handle`，它们指向同一个 `Resource`。`auto data = result.resource->bytes();` 拿到的是 `std::span<const std::byte>`，只能通过这个视图读。调用方手里同时有两样东西：让资源活着的 `result.resource`，和实际拿来读的 `data`。

这和第二章的 `player`、`pixels` 是同一对关系。硬预算改变了是否允许创建对象，拿到句柄以后，持有和借读的规则照旧。

<span id="4-字节实验玩家-reset-后为什么账上还是-4"></span>

<span id="31-4-字节实验玩家-reset-后为什么账上还是-4"></span>

### 4.2 硬预算的 4 字节实验：玩家 reset 后，为什么账上还是 4？

拿张纸，画两列。左边记「谁手里有 A 的强句柄」，右边只记「这套硬预算给活着或正在加载的资源算了几字节」。每执行完一行，两列各填一次。以下代码沿用上面的 `fill42`，重新创建一个空缓存。

~~~cpp
ResourceCache cache(4);
auto player = cache.get("a", 4, {}, fill42).resource;
auto backup = player;
player.reset();
auto first = cache.get("b", 4, {}, fill42);
backup.reset();
auto retry = cache.get("b", 4, {}, fill42);
~~~

| 执行完哪一行 | 谁还持有 A | 账上写谁 | 你能观察到什么 |
| --- | --- | --- | --- |
| 拿到 player | 缓存、player | A 的 4 | 玩家能读 A |
| 复制给 backup | 缓存、player、backup | A 的 4 | 多了句柄，没有复制像素 |
| player.reset() | 缓存、backup | A 的 4 | backup 仍能读 A |
| 第一次请求 B | 缓存、backup | A 的 4 | first.status 是 budget_exhausted，B 的加载器没有执行 |
| backup.reset() | 只有缓存 | A 的 4 | 如果现在再请求 A，仍会命中 |
| 再请求 B | 无 | B 的 4 | retry.status 是 ready，原来 A 的预算已还回 |

![4 字节预算下，请求被拒、放下句柄、重试并换成 B 的全过程](/images/cpp20-resource-cache-revised/lifetime.svg)

想先自己试一遍，可以[打开 4 字节缓存实验](/downloads/cache-budget-lab.html)，选择「严格预算 · 4 B」，依次点「取 A 并持有」「请求 B」「放下 A 句柄」「请求 B」，留意两次请求 B 的结果。

最后两行最容易看错。`backup.reset()` 的效果是让 A **具备被淘汰的条件**。缓存存在的目的就是留着可能再用的数据，所以这时仍然保留 A。等 B 再次请求，缓存才移除 A 的条目，最后一个强句柄消失，A 的载荷销毁，账从 4 变 0。然后给 B 预留 4，再加载。调用前后读到的都是 4，中间却发生了一次完整的归还与重新登记。

反过来想：如果把缓存表项强行删掉，但 `backup` 还在呢？按名字查不到 A 了，`backup` 仍然得能读到 A。因此记账要跟着活着的资源走。仅靠「表里有几个名字 × 每份多大」来估算可用预算，就会把这 4 字节算错。

**试一处小改动。** 在 `backup.reset()` 之前写 `std::weak_ptr<const ResourceCache::Resource> watch = backup;`。若只留 `watch`，重试 B 可以成功，此后 `watch.lock()` 为空。若还写了 `auto pin = watch.lock();` 并让成功取得的 `pin` 一直活到重试 B，那 B 仍会被拒绝。第 6.1 节的可选编译命令会把这个弱指针实验也跑出来。

### 4.3 先登记，再分配，最后一个持有者还账

假设缓存上限是 4 字节。线程甲进入 A 的加载器，正在填充缓冲区，四个字节还没写完，索引里自然查不到 A。这时线程乙来要 4 字节的 B。如果只把**已经放进索引**的资源算进预算，乙就会看见一张空表，也开始分配。两人各用 4 字节，上限就守不住了。

这里的 4 字节只计算载荷，也就是四个像素分量。哈希表节点、资源名、共享指针的控制信息以及分配器本身都要占用额外空间。任务处于加载中时，即使字节还没填满，也要先占好额度。因此，任务管理器里显示的进程内存不会等于 used_bytes()。

练习把登记时间提前到分配之前。登记的凭据叫 `Reservation`，保存两项信息，即哪本账（`budget_`），多少字节（`bytes_`）。下面是 `resource_cache.hpp` 中这个类的三个成员函数。

```cpp
Reservation(std::shared_ptr<Budget> budget, std::size_t bytes)
    : budget_(std::move(budget)), bytes_(bytes) {
    budget_->used.fetch_add(bytes_, std::memory_order_relaxed);
}
Reservation(Reservation&&) noexcept = default;

~Reservation() {
    if (budget_) {
        budget_->used.fetch_sub(bytes_, std::memory_order_relaxed);
    }
}
```

刚创建一张 4 字节凭据，构造函数就给 `used` 加 4。接着 `get()` 想把凭据交给即将装数据的 `Resource`。为什么这里可以一路移动，却绝不能重复扣款？

1. `Reservation(Reservation&&) = default` 让编译器逐个移动成员。源对象里的 `shared_ptr` 被移走后变空，新对象接过同一本账；普通整数成员被复制，两个对象的 `bytes_` 此时都等于 4。
2. 移动构造没有执行 `fetch_add`。转交前后依然只登记过一次。
3. 旧凭据退出作用域时，`if (budget_)` 为假，跳过减法。只有手里还握着账本的那张凭据会减 4。这就是本例的 RAII：把加账和还账分别绑在对象的构造与析构上。

再看 `Resource` 中两个成员的**声明顺序**。C++ 按声明顺序构造成员，按相反顺序析构。

```cpp
Reservation reservation_;        // 先接住凭据，最后还账
std::vector<std::byte> bytes_;   // 后分配字节，先释放缓冲区
```

这样安排连分配失败也能处理。如果 `vector` 构造时抛出异常，已经构造好的 `reservation_` 会自动析构，归还刚登记的 4 字节。若一切正常，最后一个资源句柄消失时，才先销毁 `bytes_`，再归还预算。

还有一个容易漏掉的顺序：**缓存本身可以早于资源销毁**。例如调用方把 B 的句柄保存在外层作用域。内层的缓存销毁时，它在链表里的那份句柄消失，外层句柄仍能读到 B。凭据里保存的也是账本的 `shared_ptr`，所以将来销毁 B 时，仍有一本活着的账可还。缓存、B、账本是三个对象，可以在三个不同的时刻结束生命。

#### 4.3.1 还差几个字节时，怎样决定腾不腾得出？

每次需要空间，原版会从队尾开始检查 `candidate->resource.use_count() == 1`，优先回收只剩缓存持有的条目。在单线程里，我们可以据此手算哪一项能删。在多线程里，外部的 `weak_ptr::lock()` 可能刚好取得一份新句柄，即使条目被移除，仍要按资源实际还回的额度作决定。

源码用 `size` 表示本次请求需要的字节数。先判断 `size > limit_`，超大请求直接拒绝。其余情况只要 `used_bytes() > limit_ - size` 就继续尝试腾空间。例如上限 8、本次需要 4，旧资源最多能留下 4。这样写也避开了用无符号整数直接计算 `used + size` 可能发生的溢出。

再把硬上限改成 8。A、B 各 4，背包持有 A，只有缓存持有 B。这次 C 要**整整 8**。缓存跳过 A、淘汰 B，空出 4；扫完整条链仍凑不出 8，返回 `budget_exhausted`。这时 `used_bytes()` 是 **4**。C 没进来，但 B 已经出去了，再请求 B 要重新加载。源码的算法边扫边删，没有在失败时把先前删掉的条目放回。

<span id="顺着一次-get看清锁在哪里放手"></span>

<span id="43-为什么这里还要交代单线程"></span>

## 五、顺着一次 get，看清锁在哪里放手

`std::mutex` 是互斥锁。这里的规则是：修改索引或 LRU、作出“预算够，准许登记”的决定，都要先取得同一把锁。填充 A 的字节可能很慢，只要 A 尚未交给其他读者，这段工作就可以在锁外做。一次未命中的请求经过三段。

| 时刻 | 这一段做什么 | 此时另一线程来取 B |
| --- | --- | --- |
| 持锁查找 | 检查停止请求，再查 A；若未命中，试着腾空间并登记 4 字节 | 等锁；不可能和甲同时花掉同一份余量 |
| 解锁加载 | 再检查停止请求，创建 A，把可写视图交给加载器 | 能进入缓存；A 尚未发布，但预算已包含它的 4 字节 |
| 重新持锁 | 再检查停止请求，再查一遍 A；若仍缺失，插入 LRU 和索引，返回句柄 | 以后查到的是已经填完的 A |

中间这一段在源码里长这样。变量 `lock` 是持有互斥锁的 `unique_lock`。执行 `unlock()` 之后，其他线程就能查找它们要的资源。

```cpp
Reservation reservation(budget_, size);
lock.unlock();
if (stop.stop_requested()) {
    return {Status::cancelled, {}};
}
auto resource = std::make_shared<Resource>(std::move(reservation), size);
std::forward<Loader>(load)(std::span<std::byte>(resource->bytes_), stop);
```

初读时，把最后一行读成“调用传进来的加载器，把写入范围和停止令牌交给它”就够了。`Loader&&` 用在这个需要推导 `Loader` 的函数模板里，能接收具名函数对象，也能接收临时 lambda。`std::forward` 保留调用者传入时的值类别。

预算计数为什么还要用原子加减？锁住的是缓存里的查找和登记；最后一个外部句柄却可能在另一线程销毁，根本不会经过 `get()`。原子操作保证同时还账时不会把一次减法覆盖掉。`memory_order_relaxed` 足以更新这个数字。源码中 `Budget` 只有一个成员 `std::atomic<std::size_t> used{0};`，初值为零，表示已登记的载荷字节数。保证读者取得填完的 A，靠的是**填完之后才持锁发布，读者也持锁查找**。

<span id="两个人来的都是-a为什么要再查一次"></span>

### 5.1 两个人来的都是 A，为什么要再查一次？

把上限改成 8，每份 A 为 4 字节。甲查不到 A，登记 4，解锁开始填。乙这时也查不到 A，又登记 4，也开始填。在这一刻，缓存里有几项？**索引里零项，实际已有两份待发布的数据，账上是 8。**

![两个线程同时请求 A，各占 4 字节，第二次查找让它们取得同一个已发布对象](/images/cpp20-resource-cache-revised/concurrent.svg)

假设甲先回来，复查后把它填好的 A 放入索引。乙回来时也会执行下面这段。如果命中，它把甲的 A 交给自己的调用方。函数随即返回，乙自己的临时 `resource` 失去最后一个所有者，析构还 4。最后，两人拿到的句柄指向同一个 A，账上是 4，加载器却确实执行了两次。

```cpp
if (auto hit = find_locked(key, size)) {
    return {Status::ready, std::move(hit)};
}
```

换个条件试算：若上限只有 4，甲尚在加载期间，乙来要同一个 A 会怎样？它查不到已发布的条目，也凑不出另一个 4，会直接拿到 `budget_exhausted`。练习没有“跟着甲等这一单”的队列。

<span id="中途取消和出错调用方分别看见什么"></span>

### 5.2 中途取消和出错，调用方分别看见什么？

| 发生的事 | 调用方得到什么 | 谁来收尾 |
| --- | --- | --- |
| 命中，或成功发布 | `ready` 和只读句柄 | 最后一个所有者释放资源 |
| 请求超过上限，或可回收的字节不够 | `budget_exhausted` 和空句柄 | 本次没有新凭据；腾空间时已淘汰的旧项保持移除 |
| 在停止检查处看见取消 | `cancelled` 和空句柄 | 已构造的凭据或临时资源随作用域退出而析构 |
| 加载器抛异常 | 异常传回调用处 | 临时资源析构，归还新预留的字节 |
| 在表中找到同名条目，但大小不同 | 抛出 `std::invalid_argument` | 现有条目仍在，调用者应核对资源名与大小 |

发布还得同时写两个容器。实现先向链表头插入节点，再向哈希表插入索引。假如第二步抛异常，`catch (...)` 会先 `lru_.pop_front()` 撤回新节点，再 `throw;` 原样向外抛。若少这一步，缓存会多养一个再也无法按名字查到的节点。

`stop_token` 让工作线程能询问“有人要求我停吗”。`request_stop()` 发出请求，正在读文件的加载器仍得自己找到能停下来的位置。最后一次发布前检查若已经通过，此后才发出的取消也可能赶不上本次返回。

下载包里的 `test_cancel_in_flight` 用两个初值为 1 的 `std::latch` 把这一幕固定下来。可以把每个闩锁想成一扇只开一次的门：`wait()` 等门开，`count_down()` 把计数从 1 减到 0，打开门。

1. 工作线程登记 A 的 4 字节，进入加载器。它打开第一扇门 `loading` 告知主线程“我已经进来了”，随后在第二扇门 `resume_loader` 前等待。
2. 主线程通过第一扇门，此时肯定能看到 `used_bytes() == 4`。它尝试加载 B，得到预算不足；接着对工作线程调用 `request_stop()`，再打开第二扇门。
3. 加载器恢复，看到停止请求，跳过填充。回到 `get()` 后，发布前的检查返回 `cancelled`。主线程用 `join()` 等工作线程结束，再检查预算为 0。这时重新请求 A 就能成功。

<span id="用下载包验证自己的判断"></span>

<span id="五把判断跑一遍"></span>

## 六、用下载包验证自己的判断

<span id="51-编译并观察四种结果"></span>

### 6.1 先跑单文件，亲眼看 B 加载两次

[保存 cache_walkthrough.cpp](/downloads/cache_walkthrough.cpp)。默认模式只要这一个文件。在 Visual Studio 的开发者命令行进入文件所在目录，执行：

~~~powershell
cl /std:c++20 /EHsc /utf-8 cache_walkthrough.cpp
.\cache_walkthrough.exe
~~~

使用带 C++20 标准库的 GCC 时，可执行 `g++ -std=c++20 cache_walkthrough.cpp -o cache_walkthrough`，然后运行 `./cache_walkthrough`。对照第 3.1 节的表，在输出中找这几行：

~~~text
A 在用，B 加载成功并旁路（bypass） | 缓存驻留 = 4，活载荷 = 8
放下 B，旁路对象已释放 | 缓存驻留 = 4，活载荷 = 4
重读 B 并入表（resident），A 已释放 | 缓存驻留 = 4，活载荷 = 4
再取 B 命中（hit），B 累计加载 2 次
~~~

要在同一次运行中比较第四章的硬预算，把单文件放到原版工程的 `resource_cache.hpp` 旁边，增加一个编译开关。使用 MSVC 的命令如下：

~~~powershell
cl /std:c++20 /EHsc /utf-8 /DCACHE_WALKTHROUGH_STRICT cache_walkthrough.cpp
.\cache_walkthrough.exe
~~~

使用 GCC 时，可以执行 `g++ -std=c++20 -pthread -DCACHE_WALKTHROUGH_STRICT cache_walkthrough.cpp -o cache_walkthrough`。程序先跑普通驻留预算，再跑硬预算和 8 字节 LRU。两段里 A 都还在背包手中，比较两次请求 B 的那行即可。

### 6.2 再跑原版工程的五个测试

解压[配套 C++20 源码](/downloads/cpp20-resource-cache-source.zip)，进入含有 `CMakeLists.txt` 的目录。在装有 Visual Studio 2022 C++ 桌面开发工具和 CMake 的 Windows 电脑上，用 PowerShell 执行：

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Debug
ctest --test-dir build -C Debug --output-on-failure
.\build\Debug\cache_tests.exe
```

CTest 只列一个 `resource_cache`，因为它启动一个测试程序；打开 `cache_tests.cpp` 的 `main()`，能看到里面依次执行了五个测试函数。自己运行程序，通过时会打印 `5 cache tests passed`。如果想单步看，打开生成的解决方案，把 `cache_tests` 设为启动项目，在下面任一处下断点。

| 测试函数 | 停在哪儿，观察什么 |
| --- | --- |
| `test_handle_lifetime` | 停在 `survivor.reset()`，单步后看 A 仍在缓存；再走一次申请 B，观察谁接手这 4 字节 |
| `test_lru` | 在 `lru_.erase(candidate)` 看候选项的名字；序列 A、B、A、C 应先淘汰 B |
| `test_loader_failure` | 在 `~Reservation()` 看抛异常的加载器怎样还账；再看已取消的请求即使能命中也返回取消 |
| `test_cancel_in_flight` | 在主线程读 `used_while_loading` 处停下；这时 A 还未发布，预算已满 |
| `test_concurrent_misses` | 在回锁后的 `find_locked()` 停下；两次加载完成后，比较 `first.resource == second.resource` |

### 6.3 用基准程序数加载次数

`cache_bench` 用来对照请求与实际加载次数。它用内存填充模拟加载，每份 4 KiB，上限 256 KiB，最多能为 64 份这样的数据登记预算。分别请求 32 个名字和 256 个名字，再把线程数从 1 改为 4。每个线程执行 20,000 次请求。

```powershell
cmake --build build --config Release --target cache_bench
.\build\Release\cache_bench.exe
```

先看 `loads`（实际运行加载器的次数）和 `hits`（直接复用的次数），再看 `rejected`（预算不足的次数）。接着比较 `ops/s`，也就是每秒完成的请求数。单次等待用 `p50_us` 和 `p99_us` 看：把从请求开始到返回的耗时按从小到大排列，前者取大约排在中间的样本，后者取约 99% 位置的样本，单位都是微秒。`max_sampled_bytes` 取自每次请求返回后的预算读数；两个采样点之间短暂出现过的峰值，可以用前面的闩锁测试专门观测。

<span id="回到背包里的那个像素"></span>

## 七、回到背包里的那个像素

假如今天只在自己的项目里改一个接口，可以先给“获取图标”写一句使用约定：“调用方需要跨帧使用，就保存返回的句柄。绘制函数只在本次调用内借用像素。”这句话足以决定，背包里适合存 `Handle`，绘制参数适合用 `span<const std::byte>`。

用同一个动作收尾：背包拿着 A，详情打开 B。若缓存只有一个驻留格，详情拿到可用的 B，格子里还是 A。关闭详情时 B 释放。若改用原版工程的硬预算，A 已用完所有载荷额度，这次不会执行 B 的加载器，调用方会看到 `budget_exhausted`。读到一句“缓存满了”，先问它限制的是哪笔账，再决定调用方该看见什么。

想核对标准库的精确定义，可以在读过代码后再查这三处。[C++20 草案中的 move 与 forward](https://timsong-cpp.github.io/cppwp/n4861/forward) · [weak_ptr::lock](https://timsong-cpp.github.io/cppwp/n4861/util.smartptr.weak.obs) · [span 的借用语义](https://timsong-cpp.github.io/cppwp/n4861/span.overview)
