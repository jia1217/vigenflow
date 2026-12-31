#pragma once
#include <cstdint>
#include <cstdlib>
#include <map>
#include <mutex>
#include <new>
#include <utility>
#include <vector>
namespace runtime_shapes {
// While a Scope is open, freed tensor storage is kept for the next tensor of
// the same byte size: a decode allocates the same few sizes over and over, and
// a fresh block costs page faults when first written and an munmap when freed.
// Closing the last scope frees the kept blocks.
class TensorPool {
    static constexpr size_t max_kept = size_t(4) << 30;
    std::mutex mutex_;
    std::multimap<size_t, void*> free_;
    int scopes_ = 0;
    size_t kept_ = 0;

public:
    static TensorPool& instance() {
        static TensorPool pool;
        return pool;
    }
    void* get(size_t bytes) {
        {
            std::lock_guard lock(mutex_);
            if (auto it = free_.find(bytes); it != free_.end()) {
                void* p = it->second;
                free_.erase(it);
                kept_ -= bytes;
                return p;
            }
        }
        void* p = std::aligned_alloc(64, bytes);
        if (!p) throw std::bad_alloc();
        return p;
    }
    void put(size_t bytes, void* p) {
        std::lock_guard lock(mutex_);
        if (scopes_ && kept_ + bytes <= max_kept) {
            free_.emplace(bytes, p);
            kept_ += bytes;
        } else
            std::free(p);
    }
    // Frees the kept blocks of every other size (keep_bytes 0: all of them). The decoder
    // calls it between blocks, so storage the next block cannot reuse is not held.
    void keep_only(size_t keep_bytes) {
        std::lock_guard lock(mutex_);
        for (auto it = free_.begin(); it != free_.end();)
            if (it->first != keep_bytes) {
                std::free(it->second);
                kept_ -= it->first;
                it = free_.erase(it);
            } else
                ++it;
    }
    struct Scope {
        Scope() {
            std::lock_guard lock(instance().mutex_);
            ++instance().scopes_;
        }
        ~Scope() {
            auto& pool = instance();
            std::lock_guard lock(pool.mutex_);
            if (--pool.scopes_ == 0) {
                for (auto& [bytes, p] : pool.free_) std::free(p);
                pool.free_.clear();
                pool.kept_ = 0;
            }
        }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    };
};
// Tensor storage comes from the pool and is not zero-filled: every tensor is
// fully written before it is read, and the first write then happens in parallel.
template <class T>
struct PoolAllocator {
    using value_type = T;
    PoolAllocator() = default;
    template <class U>
    PoolAllocator(const PoolAllocator<U>&) {}
    static size_t rounded(size_t n) { return (n * sizeof(T) + 63) / 64 * 64; }
    T* allocate(size_t n) { return static_cast<T*>(TensorPool::instance().get(rounded(n))); }
    void deallocate(T* p, size_t n) { TensorPool::instance().put(rounded(n), p); }
    template <class U>
    void construct(U* p) {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
    template <class U>
    bool operator==(const PoolAllocator<U>&) const {
        return true;
    }
};
using TensorStorage = std::vector<uint16_t, PoolAllocator<uint16_t>>;
}  // namespace runtime_shapes
