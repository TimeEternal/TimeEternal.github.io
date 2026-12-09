---
title: "写给 C 程序员的 C++20 资源缓存入门：从 4 字节看懂所有权"
published: 2026-12-08
description: "从 C 指针、智能指针和借用出发，读懂 C++20 资源缓存的真实代码，再逐步手算预算、淘汰与并发。附可运行源码。"
tags: [C++, C++20, 资源管理, 缓存, 并发]
category: "技术教程"
draft: false
image: ""
---

这篇文章要做一个**有固定字节预算的资源缓存**：同一个资源读过一次，下一次尽量直接复用；空间不足时，可以回收闲置资源；如果调用方还在用，就不能把那份内存当成已经腾出来的空间。

资源可以是图片、音频或地图数据。为了专心看清内存是怎么分配和释放的，练习把资源简化成「一个名字 + 一段字节」。加载器也不用读文件，只往字节缓冲区里填数字。等你读完，可以自己跟着源码回答三个问题：**谁负责让资源活着？谁只是借来看一眼？什么时候可以把这笔预算还给缓存？**

阅读路线：**先写一个最小缓存 → 学会区分拥有和借用 → 看练习的调用和实际类型 → 跟进 `get()` 的实现 → 最后拿数字逐步验算。** 默认你会 C 的指针和数组，不要求提前学过 C++ 模板或多线程。

## 1. 最小的缓存是什么样？

假设一个模块总是通过名字请求一段数据。没有缓存时，每次都要重新加载。有缓存之后，最小实现只有两条路：

**图 1｜最小缓存的两条路**

~~~text
收到资源名
    │
    ▼
查名字 → 找到了 ──→ 返回已有数据
    └── 没找到 ──→ 加载数据 ──→ 放进表 ──→ 返回
~~~

找到叫**命中**，没找到叫**未命中**。加载完成的缓冲区留在表里，以后可以再用。这段流程只讲缓存的基本形状，还没加入容量限制和所有权管理。

如果用 C 写，表里很可能放着 `malloc` 分配的指针。应用拿到地址，缓存也保存同一个地址。问题就出在这里：

| 决定 | 接下来会发生什么 |
|---|---|
| 只删表项，不 `free` | 以后按名字查不到它，但原缓冲区还在；如果没人负责释放，就会泄漏 |
| 删表项后马上 `free` | 缓冲区确实释放了，但调用方如果还读它，就在访问已释放的内存 |
| 什么都不删 | 能反复命中，但资源不断累积，缓存不再受固定预算约束 |

所以下一步还不是挑淘汰算法，**而是定义谁拥有内存、谁只是借用。**

## 2. C++ 基础：拥有、借用和观察

### 2.1 拥有是负责寿命，借用只是临时使用

在 C 里，`p = q` 只复制地址，谁调用 `free` 得靠约定。C++ 的裸指针 `T*` 也一样。它可以用来传递借用地址，但类型本身不会阻止你把这个地址误当成所有者。

先看一个和缓存无关的小例子。`std` 是标准库的命名空间；`auto` 让编译器根据右边推断变量类型。`ptr` 是 pointer（指针）的缩写。

~~~cpp
#include <memory>
#include <utility>

auto owner = std::make_unique<int>(42); // 创建一个整数，owner 拥有它
int* view = owner.get();               // view 借用地址；*view 读到 42
auto next = std::move(owner);           // next 接手，owner 变空
// 现在 view 仍能读：同一个整数还活着，所有者换成了 next。
next.reset();                           // 最后一位所有者销毁整数
// 此后 view 是悬空指针，不要再解引用。
~~~

`view` 就是**借用者**：它能访问整数，但不会让整数多活一秒。`owner` 转交所有权时，整数没有搬家；`next.reset()` 时整数才销毁。C++ 里的 `T&`（引用）也常用于借用已有对象；它本身不是通用的寿命保障。

### 2.2 三种智能指针分别解决什么问题？

| 类型 | 谁拥有对象 | 用在什么地方 |
|---|---|---|
| `std::unique_ptr<T>`（unique pointer，独占指针） | 只有一个所有者；能移动转交，不能复制 | 只有一个模块负责管理对象，其他函数临时借用 |
| `std::shared_ptr<T>`（shared pointer，共享指针） | 可以有多个所有者；复制一份就多一个所有者 | 缓存和调用方都需要独立保住对象 |
| `std::weak_ptr<T>`（weak pointer，弱指针） | 不拥有对象，不计入强引用数 | 想在以后看看共享对象是否还活着，再决定能否使用 |

共享指针会用一块控制信息记录强引用数。复制句柄增加的是**一份所有权**，不复制对象本身。最后一份强引用消失时对象销毁。弱指针还可用来查询或尝试升级；它保留的是查验所需的控制信息，不保留活着的对象。

~~~cpp
auto first = std::make_shared<int>(42); // 1 位所有者
auto second = first;                    // 2 位所有者，指向同一个整数
std::weak_ptr<int> watch = first;        // 仍是 2 位所有者

first.reset();                          // second 还在，整数仍然活着
if (auto keep = watch.lock()) {         // 成功：临时增加一位所有者
    int value = *keep;                   // 这里可以安全读取寿命仍受保护的整数
}
second.reset();                         // 最后一位所有者离开，整数销毁
auto gone = watch.lock();                // 失败：返回空的 shared_ptr
~~~

`weak_ptr` 不能直接解引用，要先用 `lock()` 获得强句柄。它也常用于打破共享所有权的循环：例如父对象拥有子对象，子对象只需知道父对象是否还在，就可以用弱引用回指。**本练习没有使用 `weak_ptr` 或 `unique_ptr` 管理资源；这里讲它们是为了看出为什么练习选 `shared_ptr`。**

### 2.3 借用一段数组：`std::span`

C 函数经常接收「首地址 + 元素个数」。C++20 的 `std::span<T>`（连续内存视图）把这两个信息装进一个值里。传给别人的是**一张指向原数组的便签**，并没有复制整段数组，也没有给数组续命。它和弱指针的区别是：**`span` 不跟踪这段内存的寿命，不能像 `weak_ptr` 一样用 `lock()` 判断并锁住存活对象。**

~~~cpp
#include <span>

int values[] = {10, 20, 30};
std::span<int> view = values;       // 借用 3 个元素，可以写
view[1] = 99;                       // 改的是 values[1]
std::span<const int> read = values; // 也借同一段数组，只能通过它读
~~~

拥有数组的作用域结束后，两个视图都不能再读。后面练习里，数组的所有者换成了资源对象内部的 `std::vector`，道理不变。

### 2.4 够读源码的左值、右值和移动

不能按等号左右判断。`int b = a;` 里的 `a` 写在右边，仍然是左值。更准确地说，广义左值（generalized lvalue，`glvalue`）能指明对象或函数的身份；它再分为左值和将亡值。右值则包括纯右值和将亡值。**将亡值两边都占：它指明身份，也是右值。**

**图 2｜一个表达式属于哪一类**

![一个表达式属于哪一类](/images/cpp20-resource-cache/diagram-03.svg)

| 表达式 | 类别 | 这里表示什么 |
|---|---|---|
| `second` | 左值（lvalue） | 指明名为 `second` 的句柄对象 |
| `std::move(second)` | 将亡值（expiring value，`xvalue`） | 仍指明同一个句柄；允许接收方转移其资源 |
| `size + 1`，假设 `size` 是整数 | 纯右值（pure rvalue，`prvalue`） | 计算一个整数结果 |
| `std::make_shared<int>(42)` | 纯右值 | 函数按值返回一个新句柄，不是对某个已命名句柄取别名 |

`T&` 是左值引用；`const T&` 也可绑定合适的临时结果。`T&&` 在下面的普通类型示例里是右值引用。记住一个重要区别：**即使变量的类型是右值引用，写出变量的名字这个表达式仍是左值。**

~~~cpp
int n = 10;
int& a = n;                      // a 是 n 的别名
const int& b = n + 1;             // b 绑定到这个临时整数
int&& c = 20;                    // c 的声明类型是右值引用
// 表达式 c 是左值；表达式 std::move(c) 是将亡值。
~~~

`std::move(x)` 本身只转换表达式类别，并不搬内存，也不承诺变量变空。何时真的转移、转移后是什么样，要看接收它的类型。这里的 `shared_ptr` 移动构造明确会把来源清空；`int` 没有这种“清空来源”的动作。`std::move(x);` 单独写一行，并不会使 `x` 失效。

## 3. 现在打开练习：一段最小的实际调用

下载包里的 `resource_cache.hpp` 是缓存本体，`cache_tests.cpp` 是功能测试，`cache_bench.cpp` 是基准程序。我们先只读本体和一个最小调用。把如下完整程序存到源码同目录，例如 `demo.cpp`；若用命令行编译，启用 C++20。它调用的是真实接口；缓存不是在这段示例里重新实现的。

~~~cpp
#include "resource_cache.hpp"
#include <iostream>

void fill42(std::span<std::byte> out, std::stop_token) {
    for (auto& byte : out) {
        byte = std::byte{42};
    }
}

int main() {
    ResourceCache cache(8);                  // 载荷预算 8 字节
    auto result = cache.get("a", 4, {}, fill42);

    if (result.status != ResourceCache::Status::ready) {
        return 1;
    }
    std::span<const std::byte> data = result.resource->bytes();
    std::cout << data.size() << " bytes, first = "
              << std::to_integer<int>(data[0]) << '\n';
}
~~~

输出是 `4 bytes, first = 42`。调用告诉缓存四件事：

| 传入的数据 | 含义 |
|---|---|
| `"a"` | 资源查找名，下文用 A 表示 |
| `4` | 请求的载荷字节数 |
| `{}` | 默认的 `std::stop_token`（停止令牌），这次没有关联取消状态 |
| `fill42` | 未命中时的加载函数，负责往缓存提供的缓冲区写数据 |

`std::byte` 表示一个字节值，不直接当整数运算，所以打印前用 `std::to_integer<int>` 转成整数。`auto& byte` 引用原缓冲区中的元素，写它才会写回去；没有 `&` 就会改到元素的副本。`fill42` 不用自己分配内存，也不用释放它。

### 3.1 读真实返回类型，再指认谁是借用者

以下是 `resource_cache.hpp` 中的实际定义，省略不相关成员：

~~~cpp
// ResourceCache 内
using Handle = std::shared_ptr<const Resource>;
enum class Status { ready, cancelled, budget_exhausted };

struct Result {
    Status status;
    Handle resource;
};

// ResourceCache::Resource 内
std::span<const std::byte> bytes() const { return bytes_; }

// ResourceCache 的私有缓存条目
struct Entry {
    std::string key;
    Handle resource;
};
~~~

`using` 给长类型取别名；`enum class` 表示一组有名字的状态值。调用成功时，`result.resource` 是持有所有权的 `Handle`；`->` 和 C 一样，用来通过指针式对象访问成员。`const Resource` 表示不能通过返回的指针修改资源，`bytes()` 返回的元素也是只读的。

**图 3｜资源只有一份，谁拥有它，谁只是借它？** 以下是加载时和返回后两个时刻，不要把它们读成同一时刻的四条引用。

~~~text
① 写入阶段：还没有对外发布
get() 内的临时 shared_ptr ──强持有──→ Resource
                                         └── vector 载荷
                                                ↑
                          fill42 的 out ──借写───┘

② 返回成功后：缓存里有条目，调用方也拿到了句柄
缓存：Entry::resource ──强持有──┐
                                ├──→ 同一个 Resource ──拥有──→ vector 载荷
调用方：result.resource ─强持有──┘                                 ↑
调用方：data（bytes() 的返回值）─────────────────────────────借读──┘
~~~

| 变量 | 谁在用 | 对寿命有什么影响 |
|---|---|---|
| `Entry::resource` | 缓存条目 | 共享拥有。条目在，资源至少有这一份强引用 |
| `result.resource` | 请求 `get()` 的调用方 | 共享拥有。只要保留它，资源就不会因缓存销毁而消失 |
| `out` | `fill42` 加载函数 | 借写。应在这次加载调用内使用，不要存起来以后继续写 |
| `data` | 调用方里实际读取字节的代码 | 借读。保留 `data` 不会延长资源寿命，需要同时保留强句柄 |

前两行拥有的是 `Resource`；后两行借的是 `Resource` 内部那段连续字节。**调用方可以同时是资源的共同所有者和字节的借用者**，因为 `result.resource` 和 `data` 是两个不同的变量。

下面的对照只示意寿命，用假设的 `getResult()` 返回一个同样类型的成功结果：

~~~cpp
auto keep = getResult().resource;  // 把强句柄保存下来
auto good = keep->bytes();         // keep 活着且不被重置，就能读 good

auto fragile = getResult().resource->bytes();
// 临时 Result 在分号处销毁。fragile 只是视图，不能保证资源仍活着。
// 若缓存仍持有资源，视图可能暂时有效；条目被淘汰后就不能读了。
~~~

这里没有给 `Resource` 增加 `weak_ptr`。即使另外保存一个弱指针，缓存也不会为了它保留资源；只有 `lock()` 成功取得的强句柄能保住资源。若要留给其他模块长期读取，传 **`Handle` 或一份独立的数据副本**，不要只传 `span`。

### 3.2 把源码的角色串起来

| 代码位置 | 这部分负责的事 | 后面去哪看 |
|---|---|---|
| `ResourceCache` 和 `Entry` | 记录名字、查找位置和淘汰顺序 | 第 5 节 |
| `Resource` | 保存一段 `vector<std::byte>` 动态连续数组，并持有预算记录 | 第 4 节 |
| `Budget` 与 `Reservation` | 记下用了多少字节，保证载荷销毁时归还 | 第 4 节 |
| `get()` | 查表、判断空间、分配、加载，并把完成的资源放进表 | 第 6 节 |

从这里开始才讨论练习的内部实现。先讲一笔空间怎么计账，再讲它按什么规则淘汰，最后把它们接到一次请求上。

## 4. 预算怎样跟着对象活着？

### 4.1 先读这三个角色

| 名字 | 里面放什么 | 负责什么 |
|---|---|---|
| `Budget` | `std::atomic<std::size_t> used{0}` | 记录已登记的字节数，可被多个线程原子修改 |
| `Reservation` | 指向 `Budget` 的共享指针，以及本笔 `bytes_` | 创建时登记，析构时归还；归还责任只能转交，不能复制 |
| `Resource` | 一份 `Reservation` 和一份 `std::vector<std::byte>` | 持有预算记录，以及实际的连续字节 |

`limit_` 是该缓存的上限，`used` 则是活着的预算记录之和，**包含已经登记但还在加载的资源**。`std::size_t` 是标准库提供的无符号大小类型，不是“固定为 32 位”的类型。代码按逻辑载荷字节记账，不包含链表节点、字符串、哈希表、共享指针的控制块、分配器额外开销，也不等于操作系统显示的进程内存。

### 4.2 构造时登记，析构时归还

这就是 **RAII（Resource Acquisition Is Initialization，资源获取即初始化）**。把取得或登记资源的动作放到构造阶段，把归还动作放到析构阶段。普通离开作用域、提前 `return`、异常导致栈展开时，已构造完成的局部对象都会按规则析构。这里登记的是预算额度，载荷由另一个成员持有。

~~~cpp
Reservation(std::shared_ptr<Budget> budget, std::size_t bytes)
    : budget_(std::move(budget)), bytes_(bytes) {
    budget_->used.fetch_add(bytes_, std::memory_order_relaxed);
}
Reservation(Reservation&&) noexcept = default;
Reservation& operator=(Reservation&&) = delete;

~Reservation() {
    if (budget_) {
        budget_->used.fetch_sub(bytes_, std::memory_order_relaxed);
    }
}
~~~

1. 冒号到花括号之间是**成员初始化列表**，在执行函数体之前初始化成员。`budget` 是本次调用的参数，`budget_` 是对象里的成员；后者接过参数的共享指针。`bytes_(bytes)` 保存字节数。
2. `fetch_add` 和 `fetch_sub` 把“读旧值并加减”作为一个原子操作；这里忽略它们返回的旧值。`memory_order_relaxed` 提供这里计数需要的原子性，但不负责发布资源内容，也不把“检查余额再登记”两步合并成一步。
3. `Reservation(Reservation&&) noexcept = default` 是默认的移动构造，逐成员执行：转交共享指针，复制普通整数。`noexcept` 写明此函数不会用异常退出。**它不会再次执行上面那个登记构造函数。**
4. `= delete` 明确禁用移动赋值；如果随便把两份已有预约互相覆盖，就可能让旧的归还责任丢失。这段代码只需要“构造新对象时接手”，不需要“给已经存在的预约重新赋值”。声明移动构造后，这个类的隐式复制操作也不可用。
5. `~Reservation()` 是析构函数。移走后的记录，其 `budget_` 已为空，析构时跳过；接手的记录才减一次。这里检测的是“还握不握着归还责任”，不是 `bytes_` 是否为零。

**图 4｜同一笔 4 字节预约转交后只还一次**

![同一笔 4 字节预约转交后只还一次](/images/cpp20-resource-cache/diagram-04.svg)

传给构造函数的通常是缓存自己的 `budget_`（一个左值）。**先复制到参数，再移交给记录的成员**，所以缓存仍能记账。随后把记录移进 `Resource`，转移的是同一笔预算责任，不是新扣一次。

~~~cpp
Resource(Reservation reservation, std::size_t size)
    : reservation_(std::move(reservation)), bytes_(size) {}

// 声明顺序：
Reservation reservation_;
std::vector<std::byte> bytes_;
~~~

成员按**声明的逆序**销毁，所以先销毁 `bytes_`，再销毁 `reservation_`。这让逻辑预算归还发生在载荷释放之后；不代表分配器一定马上把内存交还操作系统。如果缓存先销毁，但某个调用方还持有 A，A 内部的预约仍持有 `Budget`，以后依然能完成扣减。

**图 5｜缓存先销毁，账本还能活着**

![缓存先销毁，账本还能活着](/images/cpp20-resource-cache/diagram-05.svg)

## 5. 查找和淘汰：为什么用了三个容器？

这里的 **LRU（Least Recently Used，最近最少使用；按最近一次使用时间淘汰）** 是一个顺序规则。实现不仅要挑最久未用的条目，还要跳过仍被外部持有的条目。

~~~cpp
std::list<Entry> lru_;
std::unordered_map<std::string, std::list<Entry>::iterator> index_;
~~~

| 容器 | 记住了什么 | 为什么选它 |
|---|---|---|
| `vector<byte>`，动态连续数组 | 真正的载荷数据 | 加载器可以拿一段连续内存填充，读取端也可以顺序访问 |
| `list<Entry>`，双向链表 | 条目按访问新旧排队 | 已知节点位置后可用 `splice` 在同一链表内把它挪到队头，不搬载荷，原迭代器仍有效 |
| `unordered_map`，哈希表 | 从字符串名字找到链表节点的位置 | 查找通常是常数时间；不能靠哈希表顺序寻找最旧条目 |

`iterator`（迭代器）先理解为“定位容器元素的句柄”。删除某个节点后，指向它的迭代器不能再用，所以淘汰时会先删除索引，再删除链表节点。哈希查找是平均或通常常数时间，不是最坏情况保证；淘汰可能一路扫描多个被占用的节点。

下面是从实际代码摘出的尾部扫描。进入函数前，调用方已确认请求大小没有超过预算上限。`cursor` 指的是扫描边界，不是一定要删的节点。

~~~cpp
auto cursor = lru_.end();
while (used_bytes() > limit_ - size && cursor != lru_.begin()) {
    const auto candidate = std::prev(cursor);
    if (candidate->resource.use_count() == 1) {
        index_.erase(candidate->key);
        cursor = lru_.erase(candidate);
    } else {
        cursor = candidate;
    }
}
return used_bytes() <= limit_ - size;
~~~

`lru_.end()` 在最后一个节点之后，第一次 `std::prev(cursor)` 取到队尾。如果删了候选项，`erase` 会返回它原来的下一个位置；如果不能删，就把边界移到候选项。两条分支下一轮都会再向队头看一步，直到凑够空间或查遍了链表。

这里要盯住 `candidate->resource.use_count() == 1`：在这个实现中，访问索引和拿句柄的路径受同一把锁保护；缓存从尾部扫描时，如果只观察到链表节点的这一份共享所有权，就尝试移除该条目。否则跳过。**最旧条目如果仍在用，就继续往前找；如果一路都没有足够的可回收空间，本次请求就失败。** 这不是任意程序里“用 `use_count()` 就能做通用同步”的规则。

同一个名字还必须对应同一个大小：`find_locked()` 发现已缓存的资源大小与新请求不符，会抛出 `std::invalid_argument`。实际接入资源系统时，如果资源可能换版本，同样大小也不能保证内容是一份，调用方需要定义带版本的名字或额外的失效规则；本练习没有替调用者做这件事。

## 6. 跟着真实的 `get()` 走一遍

`get()` 分成三个阶段，其中第一、三段持锁，中间让可能很慢的加载在锁外进行。下面是实际分支的简化流程，接下来分别看关键代码。

~~~text
拿锁 → 检查取消 → 按名字查找 ──命中──→ 返回旧句柄
                      │ 未命中
                      ▼
          检查大小 → 尝试淘汰 → 登记预算   （还持锁）
                      │ 登记成功
                      ▼
          解锁 → 再查取消 → 创建缓冲区 → 调用加载器
                      │ 加载正常返回
                      ▼
          重新拿锁 → 再查取消 → 再查名字
                                  ├─ 已有人发布：返回对方的对象
                                  └─ 仍然没有：把自己的对象放进表
~~~

大小超过上限，或者扫描过后空间仍不够，就返回 `budget_exhausted`。观察到停止请求就返回 `cancelled`。如果加载器抛出异常，异常向外传播；两种退出路径都会让已构造的临时对象按规则析构。

**图 6｜get() 的两个持锁阶段与锁外加载**

![get() 的三段锁边界](/images/cpp20-resource-cache/diagram-07.svg)

### 6.1 第一段：拿锁，查找，登记

`std::unique_lock lock(mutex_);` 创建一个锁管理对象并取得互斥锁。这里的 `unique_lock` 不是 `unique_ptr`：一个管理锁，一个管理对象寿命。它们都用同一个 RAII 思路：退出函数时，如果 `lock` 仍持锁，它的析构函数就解锁。

先检查取消，再调用 `find_locked()`。命中就更新 LRU 位置并返回已有句柄；没命中，用 `make_room_locked(size)` 找空间。空间够才构造 `Reservation`。判断写成 `used <= limit_ - size`，先用 `size > limit_` 拒绝超大请求，避免用无符号数算出一个下溢的余额。**此时预算已经扣了，但缓冲区还未一定分配，结果也没进索引。**

### 6.2 第二段：释放锁，再分配和加载

~~~cpp
Reservation reservation(budget_, size);
lock.unlock();

if (stop.stop_requested()) {
    return {Status::cancelled, {}};
}

auto resource = std::make_shared<Resource>(std::move(reservation), size);
std::forward<Loader>(load)(std::span<std::byte>(resource->bytes_), stop);
~~~

先登记，再解锁，让其他线程不必等这次慢加载才可以查别的资源。同一把锁负责串起「查余额 → 淘汰 → 登记」；仅仅把计数器改成原子变量，并不能让多步操作变成一步。`make_shared<Resource>` 创建资源对象并返回共享指针；它把预约交给资源并构建 `vector`。`template <class Loader>` 让同一段 `get()` 可以接收不同加载器。这里的 `Loader&&` 是推导出来的**转发引用**，不能机械地当成“只能接收右值”；`std::forward` 会根据推导结果保留传入时的左值或右值性质。初读时把最后一行当成“调用加载器，传入写入视图与停止令牌”就够了。

`stop_requested()` 只是检查有没有人请求停止，不会杀线程。假如加载器不检查停止令牌，或者正卡在一个不能中断的读操作里，它不会立即停。即使如此，加载返回后仍有一次取消检查。

### 6.3 第三段：重新拿锁，检查取消和重复发布

重拿锁后先检查取消，再查一次相同名字。因为别的线程可能在你加载期间已经把 A 放了进去。只有还没命中时，才向链表插入条目并登记索引：

~~~cpp
lru_.push_front({key, resource});
try {
    index_.emplace(lru_.front().key, lru_.begin());
} catch (...) {
    lru_.pop_front();
    throw;
}
return {Status::ready, std::move(resource)};
~~~

如果链表插入成功、哈希表插入抛出异常，删除刚插入的链表节点并重新抛出异常，避免得到“链表有 A、索引查不到 A”的半成品。正常返回后，链表保留一份句柄，调用方也拿到一份。

| 退出路径 | 调用方看到什么 | 这一笔预约怎么结束 |
|---|---|---|
| 已命中 | `ready` 和现存资源 | 本次没有新登记 |
| 预算不足 | `budget_exhausted`，空句柄 | 本次没有新登记；已淘汰的旧条目不会自动恢复 |
| 登记后、创建资源前取消 | `cancelled`，空句柄 | 局部预约析构 |
| 加载抛异常 | 异常继续抛出，不是一个失败状态值 | 临时资源销毁，预约归还 |
| 加载结束后观察到取消 | `cancelled`，空句柄 | 临时资源销毁，不发布 |
| 另一线程已经发布 | `ready` 和对方已发布的资源 | 自己加载的那一份销毁 |
| 正常发布 | `ready` 和自己的资源 | 资源继续持有预约，直到最后一份句柄释放 |

## 7. 现在开始手算：从 4 字节到并发加载

下面每个小节都**重新创建一个空缓存**，它们不是连续发生的操作。名字 `"a"` 写成 A，`"b"` 写成 B，`"c"` 写成 C。表中的 `used` 是 `used_bytes()` 读到的数字；“持有 A 的份数”只数每一行操作完成后仍存活的强句柄。

### 7.1 预算 4：调用方还拿着 A，B 能进来吗？

设 `ResourceCache cache(4)`，A 和 B 的载荷各 4 字节。`fill42` 就是第 3 节写的加载器。下表为了突出所有权，在拿到结果后只保留 `.resource`，不另留一个 `Result`。

| 做了什么 | 持有 A 的一方 | 还有几份 | `used` |
|---|---|---:|---:|
| 取得 `a` | 缓存、`a` | 2 | 4 |
| `auto second = a;` | 缓存、`a`、`second` | 3 | 4 |
| `auto moved = std::move(second);` | 缓存、`a`、`moved` | 3 | 4 |
| `a.reset();` | 缓存、`moved` | 2 | 4 |
| 此时请求 B | A 仍有人用，不能淘汰；返回 `budget_exhausted` | 2 | 4 |
| `moved.reset();` | 只剩缓存；此时 A 还没销毁 | 1 | 4 |
| 重试 B，缓存移除 A | A 最后一份所有权释放 | 0 | 0 |
| 给 B 登记并加载 | B 的预算算进去 | A 已销毁 | 4 |

常见误会是以为引用计数从 3 变 2，预算也应变少。一份是**有多少所有者**，另一份是**还活着的载荷总字节数**。它们不是同一个数字。

这张表里，缓存什么时候还能查到 A、玩家什么时候还能读 A，以及 `used` 何时减少，是三个不同的问题。哪怕强行把 A 的缓存条目移除，强句柄 `moved` 还在也不会释放载荷。本练习选择**跳过**这样的条目。

如果想直接重现，把第 3 节示例的 `main()` 换成下面这一段。`assert` 是调试断言，条件不满足就中止；运行这段时用调试配置，不要定义 `NDEBUG`（禁用断言的宏）。

~~~cpp
#include <cassert>

int main() {
    ResourceCache cache(4);
    auto a = cache.get("a", 4, {}, fill42).resource;
    auto second = a;
    auto moved = std::move(second);
    a.reset();

    auto blocked = cache.get("b", 4, {}, fill42);
    assert(blocked.status == ResourceCache::Status::budget_exhausted);
    assert(cache.used_bytes() == 4);

    moved.reset();
    assert(cache.used_bytes() == 4); // 缓存条目还持有 A

    auto retry = cache.get("b", 4, {}, fill42);
    assert(retry.status == ResourceCache::Status::ready);
    assert(cache.used_bytes() == 4); // 现在是 B 的 4 字节
}
~~~

### 7.2 预算 8：三份资源都要 4，为什么先淘汰 B？

**图 7｜一次 A、B、A、C 的淘汰**

![一次 A、B、A、C 的淘汰](/images/cpp20-resource-cache/diagram-06.svg)

| 操作（预算 8；每份 4；用完放掉句柄） | 队头 → 队尾 | `used` |
|---|---|---:|
| 加载 A | A | 4 |
| 加载 B | B → A | 8 |
| 访问 A（命中，移动已有节点） | A → B | 8 |
| 加载 C，先从尾部淘汰 B | A | 4 |
| C 登记、加载并发布 | C → A | 8 |


上表每次请求结束就放掉外部返回值，例如只读取 `cache.get("a", 4, {}, fill42).status`，临时 `Result` 在整个表达式结束时销毁。若调用方一直留着 B 的 `Handle`，即使 B 排在最末，扫描也要跳过去。**访问过的顺序决定先看谁，强引用决定看到了能不能删。**

### 7.3 请求失败，也可能改变缓存

另建一个预算 8 的缓存。保留 4 字节的 A，只让缓存自己持有 4 字节的 B。现在请求一个 **8 字节**的 C，注意这次 C 的大小和上节不同：

| 步骤 | 动作 | `used` |
|---|---|---:|
| 请求前 | A 有外部句柄，B 没有 | 8 |
| 给 C 找空间 | A 被跳过，B 被淘汰 | 4 |
| 扫完仍不够 | C 需要空出全部 8 字节；返回 `budget_exhausted`，不调用 C 的加载器 | 4 |
| 之后请求 B | B 已不在表里，需要重新加载 | 8 |

这是边扫描边淘汰的结果，失败不会回滚已删的条目。另一条独立路径是已经登记了 C、加载器随后抛异常：会还 C 的新预算，同样不会复活之前淘汰的条目。

### 7.4 两个线程同时加载时，账又怎么算？

**图 8｜两个线程同时缺失 A 时账怎么算**

![两个线程同时缺失 A 时账怎么算](/images/cpp20-resource-cache/diagram-08.svg)

举个能算清楚的并发例子：预算 8，两个线程都请求 4 字节的 A，并先后完成登记。账上先从 0 到 4，再到 8。线程一先回来发布 A；线程二回来发现已经有 A，返回同一份已发布对象，并销毁自己的临时资源，账上从 8 回 4。**最终条目去重，不是加载去重。** 如果预算只有 4，第二个线程可能直接得到预算不足，并不会自动等第一个线程交付结果。为同一名字合并在途任务，是另一项设计，不是这段实现已有的能力。

### 7.5 取消测试为什么要用两个闩锁？

`test_cancel_in_flight` 用两个 `std::latch`（一次性同步闩锁）让时序可复现，不靠“睡一会儿，大概已经开始”。工作线程 A 进入加载器后，先用 `loading.count_down()` 通知主线程；然后在 `resume_loader.wait()` 等主线程放行。主线程因此能确定：**此时 A 没结束，但 4 字节已经记上了**。

| 顺序 | 主线程和工作线程做什么 | 预算 |
|---|---|---:|
| ① | A 登记 4 字节，通知“已进入加载器”，停在等候点 | 4 |
| ② | 主线程请求 B，得到 `budget_exhausted` | 4 |
| ③ | 主线程调用 `request_stop()`，再放行 A | 4 |
| ④ | A 的加载器看到停止请求，跳过填充；`get()` 返回取消 | 0 |
| ⑤ | 主线程等工作线程结束，再请求 A，验证能成功 | 4 |

工作线程是 `std::jthread`（joining thread，支持自动等候结束的线程对象）。测试显式调用 `join()`，即主线程等它结束再读取结果，避免检查到尚未写好的值。实际运行时，在最后一次停止检查通过之后才收到停止信号，当前请求仍可能返回成功；取消不是把发布过程倒回去。


## 8. 在 Visual Studio 里选一项测试跟进去

构建时选 **Debug（调试配置）**，启动项目选 `cache_tests`。看逻辑先别跑压力测试。监视 `used_bytes()`、句柄和 `lru_` 顺序，比在标准库内部逐行走更容易定位。`.sln` 是 Visual Studio solution（解决方案）文件，不是完整源码包；新环境建议由 CMake 从 `CMakeLists.txt` 重新生成。

| 从哪项测试开始 | 断点放在哪 | 先预测什么 |
|---|---|---|
| `test_handle_lifetime` | `survivor.reset()` 前后 | 放掉外部句柄后，缓存仍持有 A；什么时候才从 4 降到 0？ |
| `test_lru` | `find_locked()` 的 `splice`，以及 `lru_.erase(candidate)` | A → B → A → C，为什么删 B、不删 A？ |
| `test_loader_failure` | `~Reservation()` | 加载器抛异常后，为何可以重试？ |
| `test_cancel_in_flight` | 加载返回后那次停止检查 | 为何填过的字节不会被发布？ |
| `test_concurrent_misses` | 发布前第二次 `find_locked()` | 两次加载如何得到同一份已发布结果？ |

建议做一个小练习：在生命周期测试中复制一份 A 的句柄。释放第一份后申请 B，断言状态是 `budget_exhausted`；再释放第二份，重试并断言成功。最后想想，若用 `auto moved = std::move(second)` 替换复制，断言要不要改，应该观察哪一个变量？

做性能比较时，`cache_bench` 使用模拟填充，不代表实际磁盘加载。每份 4 KiB（kibibyte，每 KiB 是 1024 字节），预算 256 KiB，所以账面最多容纳 **256 ÷ 4 = 64 份**。32 个名字的工作集装得下；256 个名字的工作集装不下，会更常触发淘汰。每个线程执行 20,000 次请求，4 线程就有 80,000 次，不能直接用两组总耗时当速度对比。

看每秒完成量，也看 **p99（99th percentile，第 99 百分位）**：程序将延迟从小到大排序，用从零开始的下标 `(样本数 - 1) × 99 ÷ 100`（整数除法）取样本。还要分清 `loads`（调用了加载器）和最后留在缓存中的条目数；两次并发加载可能只发布一次。程序打印的最大字节数来自请求后的离散采样，不能当成对每个瞬间内存峰值的观测。**更多线程不必然更快**，但单次数据也不能证明是哪一把锁导致了延迟；先分开记录等待锁、加载和发布耗时，再定位。

## 9. 总结：这笔空间什么时候能再用？

回到开头的目标：固定预算内复用数据，而且不把仍在用的资源算成空闲。在第 7.1 节，如果调用方仍持有 A，这个缓存跳过 A，找其他可淘汰项；在这个只有 A 的 4 字节例子里，B 会失败。调用方放手之后，A 仍暂时留在缓存。等重试 B 触发淘汰，最后一份 A 的句柄释放，载荷先销毁，预约随后还账，B 才能把 4 字节登记到自己名下。

| 回答哪个问题 | 看哪段代码 |
|---|---|
| 谁让 A 继续活着？ | `shared_ptr<const Resource>` |
| 谁只是借读载荷？ | `bytes()` 返回的 `span<const std::byte>`，读者须保留一个活着的强句柄 |
| 谁保证只还一次预算？ | 只可移动的 `Reservation` 和 `~Reservation()` |
| 去哪查、先考虑淘汰谁？ | `index_` 查找，`lru_` 排序，扫描时跳过仍在用的条目 |
| 为什么解锁后仍不会超预算？ | 锁内先检查并登记；解锁之后才加载 |
| 为什么加载结束还要查一次？ | 防止同一个名字被并发发布两次 |

进一步阅读：[C++ 标准草案：表达式类别](https://eel.is/c++draft/basic.lval)、[独占指针](https://eel.is/c++draft/unique.ptr)、[共享指针](https://eel.is/c++draft/util.smartptr.shared)、[弱指针](https://eel.is/c++draft/util.smartptr.weak)、[连续内存视图](https://eel.is/c++draft/views.span)、[转发和移动辅助函数](https://eel.is/c++draft/forward)、[停止令牌](https://eel.is/c++draft/thread.stoptoken)。

### 源码下载

[下载 C++20 资源缓存练习源码（ZIP 压缩包）](/downloads/cpp20-resource-cache-source.zip)

解压后先看 `README.md`。压缩包包含 `resource_cache.hpp`、`CMakeLists.txt`、`cache_tests.cpp` 和 `cache_bench.cpp`，不包含 Visual Studio 生成目录或编译产物。用 CMake 重新生成解决方案即可。
