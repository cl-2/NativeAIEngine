#include "StreamingAsrEngine.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

#include "Logger.h"
#include "sherpa-onnx/c-api.h"

namespace native_ai {
namespace {
std::string JoinPath(const std::string& directory, const char* fileName) {
    return directory + "/" + fileName;
}
}

StreamingAsrEngine::~StreamingAsrEngine() {
    if (stream_ != nullptr) {
        SherpaOnnxDestroyOnlineStream(stream_);
    }
    if (recognizer_ != nullptr) {
        SherpaOnnxDestroyOnlineRecognizer(recognizer_);
    }
}

bool StreamingAsrEngine::Initialize(const std::string& modelDirectory) {
    const std::string encoder = JoinPath(
        modelDirectory, "encoder-epoch-99-avg-1.int8.onnx");
    const std::string decoder = JoinPath(
        modelDirectory, "decoder-epoch-99-avg-1.int8.onnx");
    const std::string joiner = JoinPath(
        modelDirectory, "joiner-epoch-99-avg-1.onnx");
    const std::string tokens = JoinPath(modelDirectory, "tokens.txt");

    SherpaOnnxOnlineTransducerModelConfig transducer{};
    transducer.encoder = encoder.c_str();
    transducer.decoder = decoder.c_str();
    transducer.joiner = joiner.c_str();

    SherpaOnnxOnlineModelConfig model{};
    model.transducer = transducer;
    model.tokens = tokens.c_str();
    model.num_threads = 2;
    model.provider = "cpu";
    model.debug = 0;

    SherpaOnnxFeatureConfig features{};
    features.sample_rate = 16000;
    features.feature_dim = 80;

    SherpaOnnxOnlineRecognizerConfig config{};
    config.feat_config = features;
    config.model_config = model;
    config.decoding_method = "modified_beam_search";
    config.max_active_paths = 4;
    config.enable_endpoint = 1;
    config.rule1_min_trailing_silence = 1.5F;
    config.rule2_min_trailing_silence = 2.5F;
    config.rule3_min_utterance_length = 20.0F;

    const auto initializationStart = std::chrono::steady_clock::now();
    LOGI("Creating streaming ASR recognizer");
    recognizer_ = SherpaOnnxCreateOnlineRecognizer(&config);
    LOGI("Streaming ASR recognizer created");
    if (recognizer_ != nullptr) {
        stream_ = SherpaOnnxCreateOnlineStream(recognizer_);
    }
    initializationMicros_.store(static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - initializationStart).count()));
    if (recognizer_ == nullptr || stream_ == nullptr) {
        lastError_ = "Failed to create sherpa-onnx online recognizer";
        return false;
    }

    // One second of silence materializes the first-run graph allocations.
    const auto warmupStart = std::chrono::steady_clock::now();
    std::vector<float> silence(16000, 0.0F);
    SherpaOnnxOnlineStreamAcceptWaveform(stream_, 16000,
                                         silence.data(), silence.size());
    while (SherpaOnnxIsOnlineStreamReady(recognizer_, stream_)) {
        SherpaOnnxDecodeOnlineStream(recognizer_, stream_);
    }
    SherpaOnnxOnlineStreamReset(recognizer_, stream_);
    warmupMicros_.store(static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - warmupStart).count()));

    initialized_.store(true);
    lastError_.clear();
    Reset();
    LOGI("Streaming ASR initialized: cold=%.3fms warmup=%.3fms",
         initializationMicros_.load() / 1000.0, warmupMicros_.load() / 1000.0);
    return true;
}

void StreamingAsrEngine::Reset() {
    if (stream_ != nullptr && recognizer_ != nullptr) {
        SherpaOnnxOnlineStreamReset(recognizer_, stream_);
    }
    decodedChunks_.store(0);
    finalResults_.store(0);
    lastDecodeMicros_.store(0);
    totalDecodeMicros_.store(0);
    totalAudioMicros_.store(0);
    maxRtf_.store(0.0);
    pendingAudioMicros_ = 0;
    std::lock_guard<std::mutex> lock(textMutex_);
    partialText_.clear();
    finalText_.clear();
}

void StreamingAsrEngine::AcceptPcm16(const std::int16_t* samples,
                                     std::size_t sampleCount,
                                     int sampleRate,
                                     int channelCount) {
    if (!initialized_.load() || samples == nullptr || sampleCount == 0 ||
        sampleRate != 16000 || channelCount != 1) {
        return;
    }
    std::vector<float> normalized(sampleCount);
    std::transform(samples, samples + sampleCount, normalized.begin(),
                   [](std::int16_t sample) {
                       return static_cast<float>(sample) / 32768.0F;
                   });
    SherpaOnnxOnlineStreamAcceptWaveform(stream_, sampleRate,
        normalized.data(), static_cast<int32_t>(normalized.size()));
    const double audioDurationMs = sampleCount * 1000.0 / sampleRate;
    DecodeReady(audioDurationMs);

    const std::string result = ReadResult();
    if (!result.empty()) {
        StorePartial(result);
    }
}

void StreamingAsrEngine::DecodeReady(double audioDurationMs) {
    const auto audioMicros = static_cast<std::uint64_t>(audioDurationMs * 1000.0);
    pendingAudioMicros_ += audioMicros;
    const auto started = std::chrono::steady_clock::now();
    std::uint64_t decodeCount = 0;
    while (SherpaOnnxIsOnlineStreamReady(recognizer_, stream_)) {
        SherpaOnnxDecodeOnlineStream(recognizer_, stream_);
        ++decodeCount;
    }
    const auto elapsed = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count());
    totalDecodeMicros_.fetch_add(elapsed);
    totalAudioMicros_.fetch_add(audioMicros);
    if (decodeCount == 0) {
        return;
    }
    decodedChunks_.fetch_add(decodeCount);
    lastDecodeMicros_.store(elapsed);
    const double rtf = pendingAudioMicros_ == 0 ? 0.0 :
        static_cast<double>(elapsed) / static_cast<double>(pendingAudioMicros_);
    pendingAudioMicros_ = 0;
    auto previousMax = maxRtf_.load();
    while (rtf > previousMax &&
           !maxRtf_.compare_exchange_weak(previousMax, rtf)) {
    }
}

std::string StreamingAsrEngine::ReadResult() const {
    const auto* result = SherpaOnnxGetOnlineStreamResult(recognizer_, stream_);
    std::string text;
    if (result != nullptr && result->text != nullptr) {
        text = result->text;
    }
    if (result != nullptr) {
        SherpaOnnxDestroyOnlineRecognizerResult(result);
    }
    return text;
}

void StreamingAsrEngine::StorePartial(const std::string& text) {
    std::lock_guard<std::mutex> lock(textMutex_);
    if (text != partialText_) {
        partialText_ = text;
#if defined(__ANDROID__)
        LOGI("ASR partial: bytes=%zu", text.size());
#else
        LOGI("ASR partial: %s", text.c_str());
#endif
    }
}

void StreamingAsrEngine::FinalizeUtterance() {
    if (!initialized_.load()) {
        return;
    }
    SherpaOnnxOnlineStreamInputFinished(stream_);
    DecodeReady(0.0);
    std::string text = ReadResult();
    {
        std::lock_guard<std::mutex> lock(textMutex_);
        if (text.empty()) {
            text = partialText_;
        }
        if (!text.empty()) {
            finalText_ = text;
            finalResults_.fetch_add(1);
#if defined(__ANDROID__)
            LOGI("ASR final: bytes=%zu", text.size());
#else
            LOGI("ASR final: %s", text.c_str());
#endif
        }
        partialText_.clear();
    }
    SherpaOnnxOnlineStreamReset(recognizer_, stream_);
}

AsrMetrics StreamingAsrEngine::GetMetrics() const {
    AsrMetrics metrics;
    metrics.initialized = initialized_.load();
    metrics.decodedChunks = decodedChunks_.load();
    metrics.finalResults = finalResults_.load();
    metrics.initializationMs = initializationMicros_.load() / 1000.0;
    metrics.warmupMs = warmupMicros_.load() / 1000.0;
    metrics.lastDecodeMs = lastDecodeMicros_.load() / 1000.0;
    const auto audio = totalAudioMicros_.load();
    metrics.averageRtf = audio == 0 ? 0.0 :
        static_cast<double>(totalDecodeMicros_.load()) / static_cast<double>(audio);
    metrics.maxRtf = maxRtf_.load();
    std::lock_guard<std::mutex> lock(textMutex_);
    metrics.partialText = partialText_;
    metrics.finalText = finalText_;
    return metrics;
}

}  // namespace native_ai
