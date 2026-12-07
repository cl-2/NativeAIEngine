#include "AndroidAudioCapture.h"

#include <android/log.h>

namespace {
constexpr const char* kLogTag = "NativeAIEngine";
constexpr int kAsrSampleRate = 16000;
}  // namespace

// Each stream owns its callback. A late notification cannot affect its replacement.
class AndroidAudioCapture::StreamErrorCallback final : public oboe::AudioStreamErrorCallback {
public:
    void onErrorAfterClose(oboe::AudioStream* /* stream */, oboe::Result error) override {
        error_.store(error, std::memory_order_release);
        __android_log_print(ANDROID_LOG_WARN, kLogTag, "Oboe stream closed: %s",
                            oboe::convertToText(error));
    }

    oboe::Result GetError() const { return error_.load(std::memory_order_acquire); }

private:
    std::atomic<oboe::Result> error_{oboe::Result::OK};
};

AndroidAudioCapture::AndroidAudioCapture(native_ai::AudioInputPipeline& pipeline)
    : pipeline_(pipeline) {}

AndroidAudioCapture::~AndroidAudioCapture() {
    Stop();
}

bool AndroidAudioCapture::Start(int requestedSessionId, int inputDeviceId) {
    if (IsRunning()) {
        return true;
    }

    lastError_.clear();
    if (!OpenStream(oboe::SharingMode::Exclusive, requestedSessionId, inputDeviceId)) {
        // Many devices reject exclusive input streams. Shared mode is the
        // expected compatibility fallback and still uses the native callback.
        if (!OpenStream(oboe::SharingMode::Shared, requestedSessionId, inputDeviceId)) {
            return false;
        }
    }

    sampleRate_.store(stream_->getSampleRate());
    channelCount_.store(stream_->getChannelCount());
    framesPerBurst_.store(stream_->getFramesPerBurst());
    sessionId_.store(static_cast<int>(stream_->getSessionId()));
    deviceId_ = stream_->getDeviceId();
    if (!pipeline_.Start(sampleRate_.load(), channelCount_.load())) {
        lastError_ = "failed to start the native audio pipeline";
        Stop();
        return false;
    }

    // Mark running before requestStart: some devices deliver the first data
    // callback synchronously while requestStart is still returning.
    running_.store(true, std::memory_order_release);
    const oboe::Result result = stream_->requestStart();
    if (result != oboe::Result::OK) {
        lastError_ = std::string("requestStart failed: ") + oboe::convertToText(result);
        Stop();
        return false;
    }

    __android_log_print(ANDROID_LOG_INFO, kLogTag,
                        "Oboe capture started: sampleRate=%d channels=%d burst=%d session=%d device=%d",
                        sampleRate_.load(), channelCount_.load(), framesPerBurst_.load(),
                        sessionId_.load(), deviceId_);
    return true;
}

void AndroidAudioCapture::Stop() {
    running_.store(false, std::memory_order_release);
    if (stream_ != nullptr && stream_->getState() != oboe::StreamState::Closed) {
        stream_->requestStop();
        stream_->close();
    }
    if (lastError_.empty()) {
        lastError_ = GetLastError();
    }
    stream_.reset();
    streamError_.reset();
    pipeline_.Stop();
    sessionId_.store(0);
    deviceId_ = 0;
}

bool AndroidAudioCapture::IsRunning() const {
    return running_.load(std::memory_order_acquire) &&
           streamError_->GetError() == oboe::Result::OK;
}

oboe::DataCallbackResult AndroidAudioCapture::onAudioReady(
    oboe::AudioStream* /* stream */, void* audioData, int32_t numFrames) {
    if (!running_.load(std::memory_order_acquire) || audioData == nullptr || numFrames <= 0) {
        return oboe::DataCallbackResult::Stop;
    }
    const auto sampleCount = static_cast<std::size_t>(numFrames) *
                             static_cast<std::size_t>(channelCount_.load());
    pipeline_.PushPcm16(static_cast<const std::int16_t*>(audioData), sampleCount);
    return oboe::DataCallbackResult::Continue;
}

bool AndroidAudioCapture::OpenStream(oboe::SharingMode sharingMode, int requestedSessionId,
                                     int inputDeviceId) {
    const auto sessionId = requestedSessionId > 0
        ? static_cast<oboe::SessionId>(requestedSessionId)
        : oboe::SessionId::Allocate;
    auto errorCallback = std::make_shared<StreamErrorCallback>();
    oboe::AudioStreamBuilder builder;
    builder.setAudioApi(oboe::AudioApi::AAudio)
        ->setDirection(oboe::Direction::Input)
        ->setDeviceId(inputDeviceId)
        ->setPerformanceMode(oboe::PerformanceMode::LowLatency)
        ->setSharingMode(sharingMode)
        ->setFormat(oboe::AudioFormat::I16)
        ->setChannelCount(oboe::ChannelCount::Mono)
        ->setSampleRate(kAsrSampleRate)
        ->setSampleRateConversionQuality(oboe::SampleRateConversionQuality::Medium)
        ->setInputPreset(oboe::InputPreset::VoiceCommunication)
        ->setSessionId(sessionId)
        ->setDataCallback(this)
        ->setErrorCallback(errorCallback);

    const oboe::Result result = builder.openStream(stream_);
    if (result == oboe::Result::OK && stream_ != nullptr) {
        streamError_ = errorCallback;
        lastError_.clear();
        return true;
    }
    lastError_ = std::string("openStream failed: ") + oboe::convertToText(result);
    stream_.reset();
    return false;
}

std::string AndroidAudioCapture::GetLastError() const {
    if (streamError_ != nullptr) {
        const auto error = streamError_->GetError();
        if (error != oboe::Result::OK) {
            return std::string("audio stream closed: ") + oboe::convertToText(error);
        }
    }
    return lastError_;
}
