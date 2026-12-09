---
title: 游戏开发中的状态机模式：从入门到精通的完整指南
published: 2026-03-13
description: "用 Unity/C# 示例比较枚举、状态对象和委托三种实现，说明层次状态、异步回调与转换测试。"
image: ""
tags: ["游戏开发", "设计模式", "状态机", "Unity", "C#", "FSM", "编程架构"]
category: 游戏编程
draft: false
---

# 游戏开发中的状态机模式：从入门到精通的完整指南

把角色放在地面，同时按住方向键、按下空格和攻击键。你希望看到什么？如果策划约定“跳跃优先”，这一帧应当起跳一次。方向键可以继续影响空中移动，攻击要等下次有效输入。要写出这个行为，先要回答三件事：角色现在能做什么，哪些输入能让它切换，切换那一刻要做哪些事。

本文从一盏台灯开始，把这三件事搬到角色，再写一个能在终端跑的巡逻敌人。最后处理游戏里最容易露馅的两帧：刚起跳却仍然接地，以及早已取消的攻击动画现在才回调。

## 一、从台灯到角色：先把规则写出来

台灯只有关闭、弱光、强光三档，每按一次按钮前进一档。第一次按，关闭变弱光。第二次按，同一个按钮却让弱光变强光。要预测结果，你必须知道灯现在在哪一档，这一档就是**状态**。按键是**事件**，从弱光切到强光是**转换**，调高亮度是转换伴随的**动作**。打开游戏时让灯处于关闭，就是指定**初始状态**。

把灯换成角色，多了一个问题：在空中按跳跃，有效吗？假设这款游戏只允许地面起跳。收到按键只是第一步，脚下确实接触地面是第二步，这个额外的判断叫**转换条件**（guard）。表中每一行都可以读成一句话。

| 当前状态 | 输入或观测 | 条件 | 转到 | 切换时做一次 |
| --- | --- | --- | --- | --- |
| 站立、行走或奔跑 | 按下空格 | 脚下有地面 | 跳跃 | 请求一次向上冲量，播放起跳动画 |
| 站立、行走或奔跑 | 按下 J | 本帧未接受跳跃 | 攻击 | 停止地面移动，启动攻击计时 |
| 地面上的角色 | 方向键有输入 | Shift 按住 / 松开 | 奔跑 / 行走 | 切换对应步态 |
| 跳跃 | 从离地变为接地 | 本次已确认离地 | 站立或移动 | 播放落地动作 |
| 攻击 | 本次攻击结束 | 没有更高优先级的打断 | 站立或移动 | 关闭本次攻击的判定 |

**先试着推一帧。** 角色站着，同时按下空格和 J。输入层把两个按键都记下，状态层按约定先检查跳跃。满足条件就转换并结束这次决策，攻击检查不会再运行。下一帧空格仍按着，只会看到“按住”，不会再产生一条“刚按下”的事件。这样的规则叫有限状态机（FSM）。用一个类表达每种行为，是后面要讲的一种实现方法。

## 二、先让枚举状态机跑起来

站在敌人的角度看，我们把方向键换成三个输入：到玩家的距离、当前血量和本次过去的时间。沿用四种行为：巡逻时在 10 米内发现玩家，追击时在 2 米内出刀，超过 20 米就放弃追击。敌人剩余血量低于 20% 时，当帧优先逃跑。为了让试玩容易验证，逃到 20 米外且血量恢复到 20% 后才重新巡逻。

<span id="一刀为什么需要三个时刻"></span>

### 2.1 一刀为什么需要三个时刻？

**进入攻击**时停住导航、把计时归零。**留在攻击**时累加时间，在越过 300 毫秒那一帧检查是否打中。**离开攻击**时恢复移动。计时到 1000 毫秒就结束一刀，回到追击重新判断距离。把伤害写在每帧都会经过的位置，一秒可能扣几十次血。下面的布尔值只记“本次出刀的命中窗口是否已经判定过”，每次重新进入攻击都会清零。

![巡逻、追击和攻击按帧切换，低血量先打断，退出攻击会恢复移动](/images/state-machine-guide/attack-frames.svg)

先读程序底部的七次 `Step`。它们就是七份输入。每次调用最多完成一次转换，转换后的新状态从下一次调用才开始推进。时间用整数毫秒便于手算，距离和百分比都假设是游戏已经校验过的正常值。

```csharp
using System;

enum Mode { Patrol, Chase, Attack, Flee }

class Enemy {
    public Mode Current { get; private set; }
    public int Hits { get; private set; }
    public int Entries { get; private set; }
    public int Exits { get; private set; }
    public bool Stopped { get; private set; }

    int attackMs;
    bool hitWindowPassed;

    public Enemy() { Enter(Mode.Patrol); }

    void Enter(Mode next) {
        Current = next;
        Entries++;
        if (next == Mode.Attack) {
            Stopped = true;
            attackMs = 0;
            hitWindowPassed = false;
        }
    }

    void Change(Mode next) {
        if (next == Current) return;
        if (Current == Mode.Attack) Stopped = false;
        Exits++;
        Enter(next);
    }

    // distance 为米，hp 为剩余百分比，dt 为本次推进的毫秒数。
    public void Step(double distance, int hp, int dt) {
        if (hp < 20 && Current != Mode.Flee) {
            Change(Mode.Flee);
            return;
        }
        switch (Current) {
            case Mode.Patrol:
                if (distance < 10) Change(Mode.Chase);
                return;
            case Mode.Chase:
                if (distance > 20) Change(Mode.Patrol);
                else if (distance < 2) Change(Mode.Attack);
                return;
            case Mode.Attack:
                attackMs += dt;
                if (!hitWindowPassed && attackMs >= 300) {
                    hitWindowPassed = true;
                    if (distance < 2) Hits++;
                }
                if (attackMs >= 1000) Change(Mode.Chase);
                return;
            case Mode.Flee:
                if (hp >= 20 && distance > 20) Change(Mode.Patrol);
                return;
        }
    }
}

class Program {
    static void Expect(bool ok, string message) {
        if (!ok) throw new Exception(message);
    }

    static void Main() {
        var e = new Enemy();
        e.Step(8, 100, 16);       // 1. 巡逻发现目标
        e.Step(1, 100, 16);       // 2. 进入攻击，从 0 ms 起算
        Expect(e.Current == Mode.Attack && e.Stopped, "进入攻击");
        e.Step(1, 100, 200);      // 3. 尚在前摇
        Expect(e.Hits == 0, "提前命中");
        e.Step(1, 100, 150);      // 4. 攻击累计 350 ms
        e.Step(1, 100, 100);      // 5. 累计 450 ms，同刀不能重复命中
        Expect(e.Hits == 1, "同一次攻击的命中次数");
        e.Step(1, 10, 600);       // 6. 低血量抢先打断
        Expect(e.Current == Mode.Flee && !e.Stopped, "攻击退出清理");
        e.Step(22, 30, 16);       // 7. 已脱离且恢复血量
        Expect(e.Current == Mode.Patrol, "逃跑结束");
        Expect(e.Entries == 5 && e.Exits == 4, "进入和退出次数");
        Console.WriteLine("Patrol -> Chase -> Attack -> Flee -> Patrol");
        Console.WriteLine("hits={0}, enter={1}, exit={2}", e.Hits, e.Entries, e.Exits);
    }
}
```

**运行方法。** 装有 .NET 8 SDK 的电脑可以执行 `dotnet new console -n EnemyFsm`，把上面完整代码替换到 `EnemyFsm/Program.cs`，然后运行 `dotnet run --project EnemyFsm`。这段 C# 只用标准库，不依赖场景、动画或导航组件。预期输出如下。

```text
Patrol -> Chase -> Attack -> Flee -> Patrol
hits=1, enter=5, exit=4
```

跟着一刀数一下。第 2 帧切到攻击，只做进入处理。第 3 帧累计 200 毫秒，距离 1 米也得等。第 4 帧累计到 350，跨过 300，命中一次。第 5 帧仍在距离内，累计时间也够，但这一刀的窗口已经用过。第 6 帧血量掉到 10%，先退出攻击再进入逃跑，移动恢复。初始巡逻也算一次进入，最后的巡逻尚未退出，所以进入总比退出多一次。

**改一个输入预测结果。** 仅把第 4 帧的距离改成 3 米。那一刀会挥空，第 5 帧再贴回来也不会补伤害。先观察“同一次攻击的命中次数”断言失败，然后把预期次数改成 0，再运行。这样你验证的是“在命中窗口那一刻是否够近”，这和“整段攻击中只要靠近过就打中”是两种玩法。

## 三、同样的规则，什么时候值得换写法？

| 你在代码里遇到的具体问题 | 写法 | 改一条攻击规则时要找哪里 |
| --- | --- | --- |
| 只有开关、巡逻等少数状态，转换表很短 | 枚举加 `switch` | 对应的 `case` 以及进入、退出处理 |
| 攻击开始借了特效、暂停导航、订阅动画，离开时要成对还原 | 状态对象 | `AttackState.Enter/Tick/Exit` 集中放在一起 |
| 临时教程或测试要把几个小回调组合起来 | 委托 | 注册该状态时传入的三个命名方法 |

<span id="把攻击行为收回一个对象"></span>

### 3.1 把攻击行为收回一个对象

上一段的 `Change` 已经有“旧状态退出 → 改当前状态 → 新状态进入”的形状。当分支多到你必须来回翻文件才能确认谁恢复导航，可以把这三个时刻提取成接口。以下是把上例改造成状态对象时的**结构片段**，`Tick` 负责读取宿主采好的输入，实际移动、伤害和动画由宿主提供。

```csharp
interface IState {
    void Enter();
    void Tick();
    void Exit();
}

sealed class Machine {
    IState current;
    public Machine(IState initial) {
        current = initial;
        current.Enter();
    }
    public void Tick() { current.Tick(); }
    public void Change(IState next) {
        if (ReferenceEquals(current, next)) return;
        current.Exit();          // Attack.Exit 恢复导航
        current = next;
        current.Enter();         // Flee.Enter 设置逃跑目标
    }
}
```

每个敌人创建自己的四个状态对象，转移时把已有对象传给机器。`AttackState` 的攻击计时属于这名敌人，把同一个可变的攻击对象交给两名敌人会让它们共用一块秒表。重复进入同一次攻击会重置计时，所以 `Change` 遇到当前对象就返回；需要连击时应明确写“下一刀”的规则。这个简版约定进入和退出只执行动作，动作中触发的转移请求由宿主排队处理。

<span id="委托方式适合多短的行为"></span>

### 3.2 委托方式适合多短的行为？

委托可以保存一个签名一致的方法。假设你做新手教程，需要把真正的播放音效替换成写日志，可以在创建巡逻状态时注入方法。下列适配器实现同一个 `IState`，因而上面的 `Machine` 也能驱动它。

```csharp
sealed class DelegateState : IState {
    readonly System.Action enter, tick, exit;
    public DelegateState(System.Action enter, System.Action tick, System.Action exit) {
        this.enter = enter;
        this.tick = tick;
        this.exit = exit;
    }
    public void Enter() { enter(); }
    public void Tick() { tick(); }
    public void Exit() { exit(); }
}
```

例如宿主注册 `new DelegateState(StartPatrol, FollowWaypoints, StopPatrol)`。开始时选巡逻目标，每次更新跟随路径，退出时清掉巡逻表现。动作很短时能从这一行读懂生命周期。发展到一次攻击有计时、命中窗口、打断和网络回包时，把这些字段放在专门的状态对象中，更容易核对谁负责清理。[Microsoft Learn 的 C# 委托指南](https://learn.microsoft.com/en-us/dotnet/csharp/programming-guide/delegates/using-delegates)

## 四、接入 Unity，跨过“同一帧”的坑

终端程序的 `Step` 是你主动调用的。换成 Unity，输入、物理和动画各有时序。下面以 **Unity 2022.3 LTS、3D 物理、传统 Input Manager** 为例。使用新版 Input System 的项目，应按项目配置的输入更新模式收集对应动作，再交给同一决策层。

**输入与物理。** 在 `Update` 读取 `Input.GetKeyDown(KeyCode.Space)`，把一次已通过规则检查的跳跃记为待消费请求。在接下来可用的 `FixedUpdate` 消费一次，给 Rigidbody 施加冲量并清掉标记。渲染一帧可能经历零次、一次或多次固定步。如果直接在每个固定步重复消费同一按键，一次输入就可能变成两次冲量。移动按住量是连续输入，可以在多个物理步沿用最新值。[Unity 2022.3 的执行顺序](https://docs.unity3d.com/2022.3/Documentation/Manual/ExecutionOrder.html) · [Input.GetKeyDown](https://docs.unity3d.com/2022.3/Documentation/ScriptReference/Input.GetKeyDown.html)

**刚起跳还踩着地。** 进入跳跃时播放动画、登记一次冲量，这时接地探针可能仍然读到上一次物理步的结果。若立刻用 `grounded == true` 判断落地，人物会在脚还没离开地面前切回站立。本次跳跃先等待一次物理观测 `grounded == false`，记下“确实离过地”，随后再次观测到接地才算落地。被低顶挡住一直未离地是另一条玩法分支，要明确由碰撞或超时取消跳跃。若两次采样之间就完成起落，使用更可靠的物理接触事件或控制器报告补充判定。

**导航和动画。** 接敌人到 NavMesh 时，把攻击的 `Stopped = true/false` 分别接到可用的 `NavMeshAgent.isStopped`。选择导航目标时先确认目标可达以及 agent 已在有效 NavMesh 上。使用计时窗口时，由逻辑层结算一次伤害，动画做对应的表现。如果改用动画事件结算，让它成为这一刀唯一的结算入口，并继续检查这是哪一刀。

<span id="为什么现在仍在攻击还不够"></span>

### 4.1 为什么“现在仍在攻击”还不够？

设第一次攻击编号 7。它被打断，角色后来又开始攻击 8。这时第一次动画的完成回调才到，单看当前枚举只会看到 `Attack`，结果可能提前结束第二刀。注册回调时记录**这一次进入的编号**，回调到达时先比对角色实例、本次编号和当前状态，再决定是否接受“攻击结束”。编号在每次进入时递增，攻击对象复用也不能把编号重置成可能与在途消息相撞的旧值。若角色由对象池复用，再携带一次生成编号，或在复用前可靠地取消并清空旧回调。

如果声音或 UI 也订阅状态变化，先完成退出和进入，再通过事件通知订阅方。订阅者要切状态时，把请求交给宿主。每帧取出本轮请求并清空容器，按已有优先级最多应用一个。处理期间新来的请求留给下一轮，这样 `Exit` 不会在自身尚未返回时重入。旧回调附带的资源归还仍按其所有权执行，只有过期的游戏动作应被丢弃。

## 五、层次、并行与存档：让状态规模可控

**层次状态。** 站立、行走和奔跑都遵守“接地时可以跳”的规则。可以给它们一个共同的父状态“地面”。先让最内层状态处理事件，它没有消费才交给父层。由行走切到奔跑时，只退出行走并进入奔跑，地面父层继续有效。由行走起跳时，依次退出行走、退出地面，再进入空中和跳跃。把这两条转换的回调顺序写下来，就能检查一次父层清理有没有被调用两遍。

**并行状态。** 若角色允许边走边射击，可以让“移动状态机”负责速度和着地，“武器状态机”负责开火和装弹。共享控制权要先约定：例如硬直时宿主拒绝移动，同时把武器打断请求交给武器机。两台机器都在一帧内直接写同一个速度，就会出现调用顺序决定手感的现象。[《Game Programming Patterns》中的 State、层次与并发状态机](https://gameprogrammingpatterns.com/state.html)

**共享数据与存档。** 巡逻和追击都会用到的最近一次发现玩家的位置，可以放在角色上下文（也常叫黑板）。攻击计时属于一次具体攻击，留在攻击状态中。需要支持中途存档时，保存稳定的状态编号、目标标识、剩余时间和“这刀是否已判定”；还原时重建导航、动画等表现。假设玩家在本刀已经命中后存档，如果载入时直接重放首次进入攻击的全部动作，就会把命中窗口重新打开。

## 六、把错误写成可以复现的输入

测试状态机时，把“有什么感觉不对”写成**上一个状态、这次输入、下一状态、本次副作用次数**。例如复现一次双伤害，日志中写入帧号、角色、上一状态、新状态、转移原因和攻击编号。看到同一攻击编号两次结算，就知道要查攻击窗口或重复订阅。只打印“进入 Attack”，很难区分两名敌人或同一角色的两次进攻。

| 测试输入 | 应观察到的现象 |
| --- | --- |
| 追击时距离恰好 2 米，随后变成 1.99 米 | 第一帧继续追击，第二帧进入攻击，验证严格小于 |
| 距离 1 米同时血量降到 19% | 进入逃跑，本帧不出刀 |
| 一次大步长从攻击 0 ms 跨到 1100 ms，目标在距离内 | 结算一次命中，然后退出攻击进入追击 |
| 在攻击前摇时被打断 | 导航已恢复，未产生本刀伤害 |
| 离开攻击 7 后又进入攻击 8，攻击 7 的完成回调才到 | 攻击 8 继续，旧完成事件不能结束新一刀 |
| 同一键按住多个渲染帧，中间穿插两个物理步 | 已接收的那次跳跃只消费一次 |

若你正在做一个新敌人，先画出它第一刀前后的四五帧。到哪一帧停住，到哪一帧扣血，到哪一帧又能移动，都能写成输入和期望。等规则能跑通，再决定用枚举保留它，还是把其中复杂的行为提成状态对象。
