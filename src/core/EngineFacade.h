#pragma once

#include <cstdint>
#include <mutex>
#include <string>

namespace native_ai {

// Platform-neutral owner for the native engine lifecycle. Platform adapters
// (NAPI/JNI/Windows) should depend on this class instead of owning AI modules.
class EngineFacade final {
public:
    enum class State {
        kCreated,
        kReady,
        kStopped,
        kError,
    };

    EngineFacade() = default;
    ~EngineFacade();

    EngineFacade(const EngineFacade&) = delete;
    EngineFacade& operator=(const EngineFacade&) = delete;

    bool Initialize(std::string workDirectory);
    void Shutdown();

    State GetState() const;
    std::uint64_t GetGeneration() const;
    std::string GetStatusText() const;

private:
    static const char* StateName(State state);

    mutable std::mutex mutex_;
    State state_ = State::kCreated;
    std::uint64_t generation_ = 0;
    std::string workDirectory_;
    std::string lastError_;
};

}  // namespace native_ai
