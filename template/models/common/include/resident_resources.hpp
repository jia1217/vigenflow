#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <typeindex>
#include <unordered_map>
#include <stdexcept>

// Owned by one fixed-resolution, fixed-LoRA pipeline. A single run uses a local
// instance per stage; a --keep_denoising worker keeps it until the worker exits.
class ResidentResources {
    struct Entry {
        std::shared_ptr<void> value;
        std::type_index type;
    };
    std::unordered_map<std::string, Entry> entries_;
    std::mutex mutex_;
public:
    template<class T, class Factory>
    T& get(const std::string& key, Factory&& factory) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            std::shared_ptr<T> value = factory();
            it = entries_.emplace(key, Entry{value, typeid(T)}).first;
        }
        if (it->second.type != typeid(T)) throw std::logic_error("Resource type mismatch: " + key);
        return *static_cast<T*>(it->second.value.get());
    }
};
