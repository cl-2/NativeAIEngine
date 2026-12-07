#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace native_ai {

struct ConversationMessage {
    std::string role;
    std::string content;
};

struct ConversationRequest {
    std::uint64_t id = 0;
    std::string userText;
    std::vector<ConversationMessage> messages;
};

struct ConversationSpeech {
    std::uint64_t id = 0;
    std::string text;
};

struct ConversationSnapshot {
    std::string state;
    std::uint64_t activeRequestId = 0;
    std::uint64_t discardedCallbacks = 0;
    bool requestPending = false;
    double stateDurationMs = 0.0;
    std::string lastUserText;
    std::string partialAssistantText;
    std::string lastAssistantText;
    std::string lastError;
};

// Platform-neutral conversation ownership. Network/model implementations may
// finish after cancellation, so every callback must carry its request id.
class ConversationCoordinator final {
public:
    enum class State {
        kIdle, kListening, kThinking, kAnswerReady, kSpeaking, kError
    };

    void StartListening();
    void Stop();
    std::uint64_t OnAsrFinal(std::string text);
    std::optional<ConversationRequest> TakePendingRequest();
    bool OnLlmChunk(std::uint64_t requestId, const std::string& chunk);
    bool OnLlmComplete(std::uint64_t requestId, std::string response);
    bool OnLlmError(std::uint64_t requestId, std::string error);
    std::optional<ConversationSpeech> TakePendingSpeech();
    bool OnTtsStarted(std::uint64_t requestId);
    bool OnTtsComplete(std::uint64_t requestId);
    bool OnTtsInterrupted(std::uint64_t requestId);
    bool OnTtsError(std::uint64_t requestId, std::string error);
    void CancelActive();
    void QueueLocalReply(std::string text);
    void ReplaceHistory(std::vector<ConversationMessage> history);

    ConversationSnapshot GetSnapshot(std::vector<ConversationMessage>* history = nullptr) const;
    std::vector<ConversationMessage> GetHistory() const;

private:
    static const char* StateName(State state);
    bool IsCurrentLocked(std::uint64_t requestId);
    void TransitionLocked(State state);
    void TrimHistoryLocked();

    mutable std::mutex mutex_;
    State state_ = State::kIdle;
    std::uint64_t activeRequestId_ = 0;
    std::uint64_t discardedCallbacks_ = 0;
    std::optional<ConversationRequest> pendingRequest_;
    std::optional<ConversationSpeech> pendingSpeech_;
    std::vector<ConversationMessage> history_;
    std::string lastUserText_;
    std::string partialAssistantText_;
    std::string lastAssistantText_;
    std::string lastError_;
    std::chrono::steady_clock::time_point stateChangedAt_ =
        std::chrono::steady_clock::now();
};

}  // namespace native_ai
