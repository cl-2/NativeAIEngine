#include "ConversationCoordinator.h"

#include <utility>

#include "Logger.h"

namespace native_ai {

void ConversationCoordinator::StartListening() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (state_ != State::kIdle && state_ != State::kError) return;
    TransitionLocked(State::kListening);
    lastError_.clear();
}

void ConversationCoordinator::Stop() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++activeRequestId_;
    pendingRequest_.reset();
    pendingSpeech_.reset();
    partialAssistantText_.clear();
    TransitionLocked(State::kIdle);
}

std::uint64_t ConversationCoordinator::OnAsrFinal(std::string text) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (text.empty() || state_ == State::kIdle) {
        return 0;
    }
    ++activeRequestId_;
    lastUserText_ = std::move(text);
    partialAssistantText_.clear();
    lastAssistantText_.clear();
    pendingSpeech_.reset();
    lastError_.clear();
    history_.push_back({"user", lastUserText_});
    TrimHistoryLocked();
    pendingRequest_ = ConversationRequest{
        activeRequestId_, lastUserText_, history_};
    TransitionLocked(State::kThinking);
    LOGI("Conversation request %llu: %s",
         static_cast<unsigned long long>(activeRequestId_), lastUserText_.c_str());
    return activeRequestId_;
}

std::optional<ConversationRequest> ConversationCoordinator::TakePendingRequest() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto request = pendingRequest_;
    pendingRequest_.reset();
    return request;
}

bool ConversationCoordinator::IsCurrentLocked(std::uint64_t requestId) {
    if (requestId != activeRequestId_ || state_ != State::kThinking) {
        ++discardedCallbacks_;
        LOGW("Discard stale LLM callback: request=%llu active=%llu state=%s",
             static_cast<unsigned long long>(requestId),
             static_cast<unsigned long long>(activeRequestId_), StateName(state_));
        return false;
    }
    return true;
}

bool ConversationCoordinator::OnLlmChunk(std::uint64_t requestId,
                                         const std::string& chunk) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!IsCurrentLocked(requestId)) return false;
    partialAssistantText_ += chunk;
    return true;
}

bool ConversationCoordinator::OnLlmComplete(std::uint64_t requestId,
                                            std::string response) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!IsCurrentLocked(requestId)) return false;
    if (response.empty()) response = partialAssistantText_;
    if (response.empty()) {
        lastError_ = "LLM returned an empty response";
        TransitionLocked(State::kError);
        return false;
    }
    lastAssistantText_ = std::move(response);
    partialAssistantText_.clear();
    history_.push_back({"assistant", lastAssistantText_});
    TrimHistoryLocked();
    pendingSpeech_ = ConversationSpeech{requestId, lastAssistantText_};
    TransitionLocked(State::kAnswerReady);
    LOGI("Conversation response %llu completed",
         static_cast<unsigned long long>(requestId));
    return true;
}

bool ConversationCoordinator::OnLlmError(std::uint64_t requestId,
                                         std::string error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!IsCurrentLocked(requestId)) return false;
    lastError_ = std::move(error);
    partialAssistantText_.clear();
    pendingSpeech_.reset();
    TransitionLocked(State::kError);
    return true;
}

std::optional<ConversationSpeech> ConversationCoordinator::TakePendingSpeech() {
    std::lock_guard<std::mutex> lock(mutex_);
    auto speech = pendingSpeech_;
    pendingSpeech_.reset();
    return speech;
}

bool ConversationCoordinator::OnTtsStarted(std::uint64_t requestId) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (requestId != activeRequestId_ || state_ != State::kAnswerReady) {
        ++discardedCallbacks_;
        return false;
    }
    TransitionLocked(State::kSpeaking);
    return true;
}

bool ConversationCoordinator::OnTtsComplete(std::uint64_t requestId) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (requestId != activeRequestId_ || state_ != State::kSpeaking) {
        ++discardedCallbacks_;
        return false;
    }
    TransitionLocked(State::kListening);
    return true;
}

bool ConversationCoordinator::OnTtsInterrupted(std::uint64_t requestId) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (requestId != activeRequestId_ || state_ != State::kSpeaking) {
        ++discardedCallbacks_;
        return false;
    }
    TransitionLocked(State::kListening);
    LOGI("Conversation speech %llu interrupted by near-end voice",
         static_cast<unsigned long long>(requestId));
    return true;
}

bool ConversationCoordinator::OnTtsError(std::uint64_t requestId,
                                         std::string error) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (requestId != activeRequestId_ ||
        (state_ != State::kAnswerReady && state_ != State::kSpeaking)) {
        ++discardedCallbacks_;
        return false;
    }
    lastError_ = std::move(error);
    pendingSpeech_.reset();
    TransitionLocked(State::kError);
    return true;
}

void ConversationCoordinator::CancelActive() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++activeRequestId_;
    pendingRequest_.reset();
    pendingSpeech_.reset();
    partialAssistantText_.clear();
    if (state_ != State::kIdle) TransitionLocked(State::kListening);
}

void ConversationCoordinator::QueueLocalReply(std::string text) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++activeRequestId_;
    pendingRequest_.reset();
    partialAssistantText_.clear();
    lastUserText_.clear();
    lastAssistantText_.clear();
    lastError_.clear();
    pendingSpeech_ = ConversationSpeech{activeRequestId_, std::move(text)};
    TransitionLocked(State::kAnswerReady);
}

void ConversationCoordinator::ReplaceHistory(std::vector<ConversationMessage> history) {
    std::lock_guard<std::mutex> lock(mutex_);
    ++activeRequestId_;
    pendingRequest_.reset();
    pendingSpeech_.reset();
    partialAssistantText_.clear();
    lastUserText_.clear();
    lastAssistantText_.clear();
    lastError_.clear();
    history_ = std::move(history);
    TrimHistoryLocked();
    if (state_ != State::kIdle) TransitionLocked(State::kListening);
}

ConversationSnapshot ConversationCoordinator::GetSnapshot(
    std::vector<ConversationMessage>* history) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (history != nullptr) {
        *history = history_;
    }
    ConversationSnapshot result;
    result.state = StateName(state_);
    result.activeRequestId = activeRequestId_;
    result.discardedCallbacks = discardedCallbacks_;
    result.requestPending = pendingRequest_.has_value();
    result.stateDurationMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - stateChangedAt_).count();
    result.lastUserText = lastUserText_;
    result.partialAssistantText = partialAssistantText_;
    result.lastAssistantText = lastAssistantText_;
    result.lastError = lastError_;
    return result;
}

std::vector<ConversationMessage> ConversationCoordinator::GetHistory() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return history_;
}

void ConversationCoordinator::TransitionLocked(State state) {
    if (state_ == state) return;
    LOGI("Conversation state: %s -> %s", StateName(state_), StateName(state));
    state_ = state;
    stateChangedAt_ = std::chrono::steady_clock::now();
}

void ConversationCoordinator::TrimHistoryLocked() {
    constexpr std::size_t kMaximumMessages = 20;
    if (history_.size() > kMaximumMessages) {
        history_.erase(history_.begin(),
                       history_.begin() + (history_.size() - kMaximumMessages));
    }
}

const char* ConversationCoordinator::StateName(State state) {
    switch (state) {
        case State::kIdle: return "IDLE";
        case State::kListening: return "LISTENING";
        case State::kThinking: return "THINKING";
        case State::kAnswerReady: return "ANSWER_READY";
        case State::kSpeaking: return "SPEAKING";
        case State::kError: return "ERROR";
    }
    return "UNKNOWN";
}

}  // namespace native_ai
