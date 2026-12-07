#include "EngineFacade.h"

#include <sstream>
#include <utility>

namespace native_ai {

EngineFacade::~EngineFacade() {
    Shutdown();
}

bool EngineFacade::Initialize(std::string workDirectory) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (workDirectory.empty()) {
        state_ = State::kError;
        lastError_ = "work directory is empty";
        return false;
    }

    workDirectory_ = std::move(workDirectory);
    lastError_.clear();
    ++generation_;
    state_ = State::kReady;
    return true;
}

void EngineFacade::Shutdown() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (state_ == State::kStopped || state_ == State::kCreated) {
        return;
    }
    state_ = State::kStopped;
    workDirectory_.clear();
}

EngineFacade::State EngineFacade::GetState() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

std::uint64_t EngineFacade::GetGeneration() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return generation_;
}

std::string EngineFacade::GetStatusText() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::ostringstream out;
    out << "state=" << StateName(state_) << ", generation=" << generation_;
    if (!workDirectory_.empty()) {
        out << ", workDir=" << workDirectory_;
    }
    if (!lastError_.empty()) {
        out << ", error=" << lastError_;
    }
    return out.str();
}

const char* EngineFacade::StateName(State state) {
    switch (state) {
        case State::kCreated: return "CREATED";
        case State::kReady: return "READY";
        case State::kStopped: return "STOPPED";
        case State::kError: return "ERROR";
    }
    return "UNKNOWN";
}

}  // namespace native_ai
