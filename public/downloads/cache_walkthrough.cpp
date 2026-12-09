#include "resource_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <memory>
#include <span>
#include <stop_token>

using Status = ResourceCache::Status;

const char* status_name(Status status) {
    switch (status) {
        case Status::ready:            return "ready";
        case Status::cancelled:        return "cancelled";
        case Status::budget_exhausted: return "budget_exhausted";
    }
    return "unknown";
}

void fill(std::span<std::byte> out, std::stop_token) {
    std::ranges::fill(out, std::byte{42});
}

void follow_one_resource() {
    ResourceCache cache(4);
    auto player = cache.get("A", 4, {}, fill).resource;
    std::weak_ptr<const ResourceCache::Resource> observer = player;

    {
        auto data = player->bytes();
        std::cout << "A 的首字节 = " << std::to_integer<int>(data[0])
                  << "，已用预算 = " << cache.used_bytes() << '\n';
    } // data 是借用。它离开作用域不会改变 A 的寿命。

    auto first = cache.get("B", 4, {}, fill);
    std::cout << "玩家还持有 A，请求 B = " << status_name(first.status) << '\n';

    player.reset();
    std::cout << "玩家放下 A，已用预算 = " << cache.used_bytes() << '\n';
    {
        auto reader = observer.lock(); // 缓存仍持有 A，因此可以取得新的强句柄。
        auto second = cache.get("B", 4, {}, fill);
        std::cout << "观察者锁定 A = " << static_cast<bool>(reader)
                  << "，此时请求 B = " << status_name(second.status) << '\n';
    } // reader 离开作用域，A 只剩缓存持有。

    auto third = cache.get("B", 4, {}, fill);
    std::cout << "放下 reader 后重试 B = " << status_name(third.status)
              << "，A 已过期 = " << observer.expired()
              << "，已用预算 = " << cache.used_bytes() << '\n';
}

void follow_lru() {
    ResourceCache cache(8);
    int loads_a = 0, loads_b = 0, loads_c = 0;
    auto request = [&](const char* key, int& load_count) {
        auto result = cache.get(key, 4, {}, [&](auto out, auto stop) {
            ++load_count;
            fill(out, stop);
        });
        std::cout << "请求 " << key << " = " << status_name(result.status)
                  << "，累计加载 A/B/C = " << loads_a << '/' << loads_b << '/'
                  << loads_c << "，已用预算 = " << cache.used_bytes() << '\n';
    }; // 每次调用返回时 result 随之销毁，不把额外句柄留到下一步。

    request("A", loads_a);
    request("B", loads_b);
    request("A", loads_a); // 命中，A 移到队首。
    request("C", loads_c); // 淘汰最久没访问的 B。
    request("B", loads_b); // 此次 B 要重新加载，B 的计数从 1 变 2。
}

int main() {
    std::cout << std::boolalpha;
    follow_one_resource();
    follow_lru();
}
