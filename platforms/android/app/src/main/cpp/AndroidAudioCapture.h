#pragma once

#include <atomic>
#include <memory>
#include <string>

#include <oboe/Oboe.h>

#include "AudioInputPipeline.h"

class AndroidAudioCapture final : public oboe::AudioStreamDataCallback {
public:
    explicit AndroidAudioCapture(native_ai::AudioInputPipeline& pipeline);
    ~AndroidAudioCapture() override;

    // Stream lifecycle and status access run on the Android main thread.
    bool Start(int requestedSessionId, int inputDeviceId);
    void Stop();
    bool IsRunning() const;
    int GetSampleRate() const { return sampleRate_.load(); }
    int GetFramesPerBurst() const { return framesPerBurst_.load(); }
    int GetSessionId() const { return sessionId_.load(); }
    int GetDeviceId() const { return deviceId_; }
    std::string GetLastError() const;

    oboe::DataCallbackResult onAudioReady(oboe::AudioStream* stream,
                                          void* audioData,
                                          int32_t numFrames) override;
private:
    class StreamErrorCallback;
    bool OpenStream(oboe::SharingMode sharingMode, int requestedSessionId, int inputDeviceId);

    native_ai::AudioInputPipeline& pipeline_;
    std::shared_ptr<oboe::AudioStream> stream_;
    std::shared_ptr<StreamErrorCallback> streamError_;
    std::atomic<bool> running_{false};
    std::atomic<int> sampleRate_{0};
    std::atomic<int> channelCount_{1};
    std::atomic<int> framesPerBurst_{0};
    std::atomic<int> sessionId_{0};
    int deviceId_ = 0;
    std::string lastError_;
};
