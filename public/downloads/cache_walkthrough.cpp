// C++20. By default this file is self-contained.
// Optional: define CACHE_WALKTHROUGH_STRICT and add the accompanying
// resource_cache.hpp to the include path to also run the strict-budget exercise.
#include <array>
#include <cstddef>
#include <functional>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

using FourBytes = std::array<std::byte, 4>;

// 单线程示例。只有一个 4 字节驻留槽；调用方可以另持旁路资源。
class DisplayCache {
    struct Ledger {
        std::size_t live = 0;
    };

public:
    class Asset {
    public:
        Asset(std::shared_ptr<Ledger> ledger, std::string_view key, FourBytes bytes)
            : ledger_(std::move(ledger)), key_(key), data_(bytes) {
            ledger_->live += data_.size();
        }
        Asset(const Asset&) = delete;
        Asset& operator=(const Asset&) = delete;
        ~Asset() { ledger_->live -= data_.size(); }

        std::string_view key() const noexcept { return key_; }
        std::span<const std::byte> bytes() const noexcept { return data_; }

    private:
        std::shared_ptr<Ledger> ledger_;  // Asset 比缓存活得久时仍能正常还账。
        std::string key_;
        FourBytes data_;
    };

    using Handle = std::shared_ptr<const Asset>;
    using Loader = std::function<FourBytes(std::string_view)>;
    enum class Source { hit, resident, bypass };
    struct Result {
        Source source;
        Handle asset;
    };

    explicit DisplayCache(Loader load) : load_(std::move(load)) {}
    DisplayCache(const DisplayCache&) = delete;
    DisplayCache& operator=(const DisplayCache&) = delete;

    Result get(std::string_view key) {
        if (resident_ && resident_->key() == key) {
            return {Source::hit, resident_};
        }
        // 先加载成功，再决定是否替换。加载器抛异常时原槽位保持有效。
        auto incoming = std::make_shared<const Asset>(ledger_, key, load_(key));
        if (resident_ && resident_.use_count() > 1) {
            return {Source::bypass, std::move(incoming)};
        }
        resident_ = incoming;
        return {Source::resident, std::move(incoming)};
    }

    std::size_t cached_bytes() const noexcept { return resident_ ? resident_->bytes().size() : 0; }
    std::size_t live_bytes() const noexcept { return ledger_->live; }

private:
    Loader load_;
    std::shared_ptr<Ledger> ledger_ = std::make_shared<Ledger>();
    Handle resident_;
};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void follow_resident_budget() {
    using Source = DisplayCache::Source;
    int loads_b = 0;
    // 教学用的内存加载器：A 的首字节为 42，B 的首字节为 66。
    // 每次调用都生成一份新的四字节像素；命中缓存时不会调用它。
    DisplayCache cache([&](std::string_view key) -> FourBytes {
        FourBytes pixels{};
        if (key == "A") {
            pixels[0] = std::byte{42};
        } else if (key == "B") {
            pixels[0] = std::byte{66};
            ++loads_b;
        } else {
            throw std::invalid_argument("unknown resource");
        }
        return pixels;
    });
    auto show = [&](const char* step) {
        std::cout << step << " | 缓存驻留 = " << cache.cached_bytes()
                  << "，活载荷 = " << cache.live_bytes() << '\n';
    };

    auto player = cache.get("A").asset;
    std::weak_ptr<const DisplayCache::Asset> observer_a = player;
    {
        auto data = player->bytes();  // span 只借读，player 保证此处可以访问 A。
        std::cout << "A 的首字节 = " << std::to_integer<int>(data[0]) << '\n';
    }
    check(cache.cached_bytes() == 4 && cache.live_bytes() == 4, "A should be resident");
    show("玩家持有 A");

    auto first_b = cache.get("B");
    check(first_b.source == Source::bypass && first_b.asset->bytes()[0] == std::byte{66},
          "B should load successfully by bypass");
    check(cache.cached_bytes() == 4 && cache.live_bytes() == 8 && loads_b == 1,
          "A and B should both be alive");
    std::weak_ptr<const DisplayCache::Asset> observer_b = first_b.asset;
    show("A 在用，B 加载成功并旁路（bypass）");

    first_b.asset.reset();
    check(observer_b.expired() && cache.live_bytes() == 4, "bypassed B should be released");
    show("放下 B，旁路对象已释放");

    player.reset();
    {
        auto reader = observer_a.lock();  // 缓存还握着 A，暂时可以重新取得强句柄。
        check(reader && reader->bytes()[0] == std::byte{42}, "resident A should still be readable");
    }  // reader 放手，现在 A 才只剩缓存持有。
    show("放下 A，A 仍驻留且现在可以淘汰");

    auto second_b = cache.get("B");
    check(second_b.source == Source::resident && observer_a.expired() && loads_b == 2,
          "B should reload, evict A and enter the cache");
    check(cache.cached_bytes() == 4 && cache.live_bytes() == 4, "only B should remain");
    show("重读 B 并入表（resident），A 已释放");

    auto hit_b = cache.get("B");
    check(hit_b.source == Source::hit && hit_b.asset == second_b.asset && loads_b == 2,
          "a cache hit should share B without loading");
    std::cout << "再取 B 命中（hit），B 累计加载 " << loads_b << " 次\n";
}

#ifdef CACHE_WALKTHROUGH_STRICT
#include "resource_cache.hpp"
#include <algorithm>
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

#endif

int main() {
    try {
        std::cout << std::boolalpha << "【4 字节驻留预算】\n";
        follow_resident_budget();
#ifdef CACHE_WALKTHROUGH_STRICT
        std::cout << "\n【独立练习：4 字节存活预算与 8 字节 LRU】\n";
        follow_one_resource();
        follow_lru();
#endif
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
