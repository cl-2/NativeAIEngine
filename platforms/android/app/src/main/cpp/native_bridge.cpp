#include <jni.h>

#include <android/log.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>

#include "AndroidAudioCapture.h"
#include "ConversationCoordinator.h"
#include "EngineFacade.h"
#include "llm/GgufLlmEngine.h"
#include "SileroVadEngine.h"
#include "StreamingAsrEngine.h"

namespace {

constexpr const char* kLogTag = "NativeAIEngine";

struct AndroidEngineContext {
    native_ai::EngineFacade engine;
    native_ai::AudioInputPipeline audioPipeline;
    native_ai::SileroVadEngine vad;
    native_ai::StreamingAsrEngine asr;
    native_ai::ConversationCoordinator conversation;
    std::mutex transcriptMutex;
    std::string pendingTranscript;
    std::atomic<bool> ttsPlaybackActive{false};
    std::atomic<bool> bargeInEnabled{false};
    std::atomic<bool> pendingBargeIn{false};
    std::atomic<int> bargeInCandidateSamples{0};
    std::atomic<std::uint64_t> bargeInCount{0};
    AndroidAudioCapture audioCapture{audioPipeline};
};

struct AndroidLocalLlm {
    GgufLlmEngine engine;
    std::string modelPath;
    jlong revision = 0;
    std::atomic<unsigned> cancelEpoch{0};
};

AndroidEngineContext* FromHandle(jlong handle) {
    return reinterpret_cast<AndroidEngineContext*>(handle);
}

std::string ToString(JNIEnv* env, jstring value) {
    if (value == nullptr) return {};
    const auto stringClass = env->GetObjectClass(value);
    const auto getBytes = env->GetMethodID(stringClass, "getBytes", "(Ljava/lang/String;)[B");
    const auto charset = env->NewStringUTF("UTF-8");
    const auto bytes = static_cast<jbyteArray>(env->CallObjectMethod(value, getBytes, charset));
    if (bytes == nullptr) return {};
    std::string result(env->GetArrayLength(bytes), '\0');
    if (!result.empty()) {
        env->GetByteArrayRegion(bytes, 0, static_cast<jsize>(result.size()),
                                reinterpret_cast<jbyte*>(result.data()));
    }
    return result;
}

jstring ToJavaString(JNIEnv* env, const std::string& value) {
    const auto length = static_cast<jsize>(value.size());
    const auto bytes = env->NewByteArray(length);
    if (bytes == nullptr) return nullptr;
    if (length != 0) {
        env->SetByteArrayRegion(bytes, 0, length,
                                reinterpret_cast<const jbyte*>(value.data()));
    }
    const auto stringClass = env->FindClass("java/lang/String");
    const auto constructor = env->GetMethodID(stringClass, "<init>", "([BLjava/lang/String;)V");
    const auto charset = env->NewStringUTF("UTF-8");
    return static_cast<jstring>(env->NewObject(stringClass, constructor, bytes, charset));
}

std::string EscapeJson(const std::string& value) {
    std::ostringstream out;
    for (const unsigned char character : value) {
        switch (character) {
            case '\"': out << "\\\""; break;
            case '\\': out << "\\\\"; break;
            case '\b': out << "\\b"; break;
            case '\f': out << "\\f"; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default:
                if (character < 0x20) {
                    constexpr char kHex[] = "0123456789abcdef";
                    out << "\\u00" << kHex[character >> 4]
                        << kHex[character & 0x0f];
                } else {
                    out << static_cast<char>(character);
                }
        }
    }
    return out.str();
}

void WriteMessages(std::ostream& out, const std::vector<native_ai::ConversationMessage>& messages) {
    out << '[';
    for (std::size_t index = 0; index < messages.size(); ++index) {
        if (index != 0) out << ',';
        out << "{\"role\":\"" << EscapeJson(messages[index].role)
            << "\",\"content\":\"" << EscapeJson(messages[index].content) << "\"}";
    }
    out << ']';
}

std::vector<native_ai::ConversationMessage> ReadMessages(
    JNIEnv* env, jobjectArray roles, jobjectArray contents) {
    std::vector<native_ai::ConversationMessage> messages;
    if (roles == nullptr || contents == nullptr) return messages;
    const jsize count = env->GetArrayLength(roles);
    if (count != env->GetArrayLength(contents)) return messages;
    for (jsize index = 0; index < count; ++index) {
        const auto role = static_cast<jstring>(env->GetObjectArrayElement(roles, index));
        const auto content = static_cast<jstring>(env->GetObjectArrayElement(contents, index));
        messages.push_back({ToString(env, role), ToString(env, content)});
        env->DeleteLocalRef(role);
        env->DeleteLocalRef(content);
    }
    return messages;
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_nativeaiengine_LocalLlmClient_nativeCreate(
    JNIEnv*, jobject) {
    return reinterpret_cast<jlong>(new AndroidLocalLlm());
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_nativeaiengine_LocalLlmClient_nativeCancel(JNIEnv*, jobject, jlong handle) {
    auto& runtime = *reinterpret_cast<AndroidLocalLlm*>(handle);
    runtime.cancelEpoch.fetch_add(1);
    runtime.engine.CancelGeneration();
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_nativeaiengine_LocalLlmClient_nativeDestroy(JNIEnv*, jobject, jlong handle) {
    delete reinterpret_cast<AndroidLocalLlm*>(handle);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativeaiengine_LocalLlmClient_nativeGenerate(
    JNIEnv* env, jobject, jlong handle, jstring modelPath, jlong revision, jobjectArray roles,
    jobjectArray contents, jobject sink) {
    auto& runtime = *reinterpret_cast<AndroidLocalLlm*>(handle);
    const auto epoch = runtime.cancelEpoch.load();
    const auto path = ToString(env, modelPath);
    if (runtime.modelPath != path || runtime.revision != revision) {
        runtime.engine.Release();
        runtime.modelPath.clear();
        LlmConfig config;
        config.modelPath = path;
        config.maxTokens = 128;
        if (!runtime.engine.Init(config)) return nullptr;
        runtime.modelPath = path;
        runtime.revision = revision;
    }
    if (runtime.cancelEpoch.load() != epoch) return nullptr;

    std::vector<std::pair<std::string, std::string>> prompt;
    for (auto& message : ReadMessages(env, roles, contents)) {
        prompt.emplace_back(std::move(message.role), std::move(message.content));
    }
    const auto sinkClass = env->GetObjectClass(sink);
    const auto accept = env->GetMethodID(sinkClass, "accept", "(Ljava/lang/String;)Z");
    if (accept == nullptr) return nullptr;
    std::string answer;
    runtime.engine.CallStreamingBlocking(prompt, [&](const std::string& token) {
        if (env->PushLocalFrame(8) != JNI_OK) return false;
        const auto text = ToJavaString(env, token);
        const bool keepGoing = text != nullptr && env->CallBooleanMethod(sink, accept, text);
        env->PopLocalFrame(nullptr);
        return keepGoing && !env->ExceptionCheck();
    }, [&](const std::string& text, bool success) {
        if (success) answer = text;
    });
    if (answer.empty() || env->ExceptionCheck()) return nullptr;
    return ToJavaString(env, answer);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeReplaceHistory(
    JNIEnv* env, jobject, jlong handle, jobjectArray roles, jobjectArray contents) {
    if (auto* context = FromHandle(handle)) {
        context->conversation.ReplaceHistory(ReadMessages(env, roles, contents));
    }
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeCreate(
    JNIEnv* env, jobject /* thiz */, jstring work_directory,
    jstring vad_model_path, jstring asr_model_directory,
    jboolean initialize_asr) {
    auto context = std::make_unique<AndroidEngineContext>();
    if (!context->engine.Initialize(ToString(env, work_directory))) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                            "Failed to initialize shared C++ core");
        return 0;
    }

    const std::string vadModelPath = ToString(env, vad_model_path);
    if (!context->vad.Initialize(vadModelPath)) {
        __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                            "VAD initialization failed: %s",
                            context->vad.GetLastError().c_str());
    }
    if (initialize_asr == JNI_TRUE) {
        const std::string asrModelDirectory = ToString(env, asr_model_directory);
        if (!context->asr.Initialize(asrModelDirectory)) {
            __android_log_print(ANDROID_LOG_ERROR, kLogTag,
                                "ASR initialization failed: %s",
                                context->asr.GetLastError().c_str());
        }
    } else {
        __android_log_print(ANDROID_LOG_INFO, kLogTag,
                            "ASR initialization skipped for control-path regression");
    }
    auto* contextPointer = context.get();
    context->audioPipeline.SetFrameProcessor(
        [contextPointer](const std::int16_t* samples, std::size_t sampleCount,
                         int sampleRate, int channelCount) {
            const auto previousVad = contextPointer->vad.GetMetrics();
            contextPointer->vad.AcceptPcm16(samples, sampleCount,
                                            sampleRate, channelCount);
            const auto currentVad = contextPointer->vad.GetMetrics();
            if (contextPointer->ttsPlaybackActive.load(
                    std::memory_order_relaxed)) {
                if (!contextPointer->bargeInEnabled.load(
                        std::memory_order_relaxed)) {
                    return;
                }
                constexpr int kCandidateWindowMs = 300;
                if (currentVad.speechStarts > previousVad.speechStarts) {
                    contextPointer->bargeInCandidateSamples.store(
                        sampleRate * channelCount * kCandidateWindowMs / 1000);
                }
                const int remaining = contextPointer->bargeInCandidateSamples.load();
                if (!currentVad.speechDetected || remaining <= 0) return;
                contextPointer->bargeInCandidateSamples.store(
                    std::max(0, remaining - static_cast<int>(sampleCount)));
                double squareSum = 0.0;
                for (std::size_t index = 0; index < sampleCount; ++index) {
                    const double value = samples[index] / 32768.0;
                    squareSum += value * value;
                }
                const double rms = sampleCount == 0 ? 0.0 :
                    std::sqrt(squareSum / static_cast<double>(sampleCount));
                constexpr double kBargeInRmsThreshold = 0.015;
                if (rms >= kBargeInRmsThreshold &&
                    contextPointer->ttsPlaybackActive.exchange(false)) {
                    contextPointer->bargeInCandidateSamples.store(0);
                    contextPointer->pendingBargeIn.store(true);
                    contextPointer->bargeInCount.fetch_add(1);
                    __android_log_print(ANDROID_LOG_INFO, kLogTag,
                                        "Barge-in detected: rms=%.4f", rms);
                } else {
                    return;
                }
            }
            contextPointer->asr.AcceptPcm16(samples, sampleCount,
                                            sampleRate, channelCount);
            if (currentVad.speechEnds > previousVad.speechEnds) {
                const auto previousAsr = contextPointer->asr.GetMetrics();
                contextPointer->asr.FinalizeUtterance();
                const auto currentAsr = contextPointer->asr.GetMetrics();
                if (currentAsr.finalResults > previousAsr.finalResults &&
                    !currentAsr.finalText.empty()) {
                    std::lock_guard<std::mutex> lock(contextPointer->transcriptMutex);
                    contextPointer->pendingTranscript = currentAsr.finalText;
                }
            }
        });

    __android_log_print(ANDROID_LOG_INFO, kLogTag,
                        "Shared C++ core initialized: %s",
                        context->engine.GetStatusText().c_str());
    return reinterpret_cast<jlong>(context.release());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeGetStatus(
    JNIEnv* env, jobject /* thiz */, jlong handle) {
    auto* context = FromHandle(handle);
    const std::string status = context == nullptr
        ? "state=INVALID_HANDLE"
        : context->engine.GetStatusText();
    return ToJavaString(env, status);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeStartCapture(
    JNIEnv* /* env */, jobject /* thiz */, jlong handle, jint sessionId, jint inputDeviceId) {
    auto* context = FromHandle(handle);
    if (context == nullptr) {
        return JNI_FALSE;
    }
    if (context->audioCapture.IsRunning()) {
        return JNI_TRUE;
    }
    context->audioCapture.Stop();
    context->vad.Reset();
    context->asr.Reset();
    if (!context->audioCapture.Start(sessionId, inputDeviceId)) {
        return JNI_FALSE;
    }
    context->conversation.StartListening();
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeStopCapture(
    JNIEnv* /* env */, jobject /* thiz */, jlong handle) {
    auto* context = FromHandle(handle);
    if (context != nullptr) {
        context->audioCapture.Stop();
        {
            std::lock_guard<std::mutex> lock(context->transcriptMutex);
            context->pendingTranscript.clear();
        }
        context->conversation.Stop();
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeIsCaptureRunning(
    JNIEnv* /* env */, jobject /* thiz */, jlong handle) {
    auto* context = FromHandle(handle);
    return context != nullptr && context->audioCapture.IsRunning()
        ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeGetAudioMetrics(
    JNIEnv* env, jobject /* thiz */, jlong handle) {
    auto* context = FromHandle(handle);
    if (context == nullptr) {
        return env->NewStringUTF("Audio pipeline is not initialized.");
    }

    const auto metrics = context->audioPipeline.GetMetrics();
    const auto vad = context->vad.GetMetrics();
    const auto asr = context->asr.GetMetrics();
    const auto conversation = context->conversation.GetSnapshot();
    std::ostringstream out;
    out.setf(std::ios::fixed);
    out.precision(4);
    out << "Capture: " << (context->audioCapture.IsRunning() ? "RUNNING" : "STOPPED")
        << "\nSample rate: " << metrics.sampleRate << " Hz"
        << "\nChannels: " << metrics.channelCount
        << "\nFrames captured: " << metrics.capturedFrames
        << "\nFrames processed: " << metrics.processedFrames
        << "\nDropped frames: " << metrics.droppedFrames
        << "\nRMS: " << metrics.rms
        << "\nRing buffer: " << metrics.bufferFillRatio * 100.0 << "%"
        << "\nFrames/burst: " << context->audioCapture.GetFramesPerBurst()
        << "\nAudio session: " << context->audioCapture.GetSessionId()
        << "\nInput device ID: " << context->audioCapture.GetDeviceId()
        << "\n\nSilero VAD: " << (vad.initialized ? "READY" : "ERROR")
        << "\nVoice state: " << (vad.speechDetected ? "SPEECH" : "SILENCE")
        << "\nVAD initialization (cold): " << vad.initializationMs << " ms"
        << "\nVAD windows: " << vad.inferenceCalls
        << "\nSpeech start/end: " << vad.speechStarts << "/" << vad.speechEnds
        << "\nVAD latency last/avg/max: " << vad.lastInferenceMs << "/"
        << vad.averageInferenceMs << "/" << vad.maxInferenceMs << " ms"
        << "\n\nStreaming ASR: " << (asr.initialized ? "READY" : "ERROR")
        << "\nASR cold/warmup: " << asr.initializationMs << "/"
        << asr.warmupMs << " ms"
        << "\nDecode chunks: " << asr.decodedChunks
        << "\nDecode last: " << asr.lastDecodeMs << " ms"
        << "\nRTF avg/max: " << asr.averageRtf << "/" << asr.maxRtf
        << "\nPartial: " << (asr.partialText.empty() ? "-" : asr.partialText)
        << "\nFinal: " << (asr.finalText.empty() ? "-" : asr.finalText)
        << "\n\nConversation: " << conversation.state
        << "\nRequest ID: " << conversation.activeRequestId
        << "\nStale callbacks discarded: " << conversation.discardedCallbacks
        << "\nBarge-in monitor: "
        << (context->ttsPlaybackActive.load()
                ? (context->bargeInEnabled.load() ? "AEC_ACTIVE" : "HALF_DUPLEX")
                : "IDLE")
        << "\nBarge-ins: " << context->bargeInCount.load()
        << "\nUser: "
        << (conversation.lastUserText.empty() ? "-" : conversation.lastUserText)
        << "\nAssistant: "
        << (conversation.lastAssistantText.empty()
                ? (conversation.partialAssistantText.empty()
                       ? "-" : conversation.partialAssistantText)
                : conversation.lastAssistantText);
    if (!conversation.lastError.empty()) {
        out << "\nLLM error: " << conversation.lastError;
    }
    if (!vad.initialized && !context->vad.GetLastError().empty()) {
        out << "\nVAD error: " << context->vad.GetLastError();
    }
    if (!asr.initialized && !context->asr.GetLastError().empty()) {
        out << "\nASR error: " << context->asr.GetLastError();
    }
    const std::string error = context->audioCapture.GetLastError();
    if (!error.empty()) {
        out << "\nLast error: " << error;
    }
    return ToJavaString(env, out.str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeGetChatState(
    JNIEnv* env, jobject /* thiz */, jlong handle) {
    auto* context = FromHandle(handle);
    if (context == nullptr) return env->NewStringUTF("{}");
    std::vector<native_ai::ConversationMessage> history;
    const auto snapshot = context->conversation.GetSnapshot(&history);
    const auto asr = context->asr.GetMetrics();
    std::ostringstream out;
    out << "{\"state\":\"" << snapshot.state
        << "\",\"reply\":\"" << EscapeJson(snapshot.partialAssistantText)
        << "\",\"transcript\":\"" << EscapeJson(asr.partialText)
        << "\",\"error\":\"" << EscapeJson(snapshot.lastError) << "\",\"messages\":";
    WriteMessages(out, history);
    out << '}';
    return ToJavaString(env, out.str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeTakeLlmRequest(
    JNIEnv* env, jobject /* thiz */, jlong handle) {
    auto* context = FromHandle(handle);
    if (context == nullptr) return env->NewStringUTF("");
    const auto request = context->conversation.TakePendingRequest();
    if (!request.has_value()) return env->NewStringUTF("");

    std::ostringstream json;
    json << "{\"id\":" << request->id << ",\"messages\":";
    WriteMessages(json, request->messages);
    json << '}';
    return ToJavaString(env, json.str());
}

extern "C" JNIEXPORT jlong JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeSubmitText(
    JNIEnv* env, jobject /* thiz */, jlong handle, jstring text) {
    auto* context = FromHandle(handle);
    if (context == nullptr) return 0;
    context->conversation.StartListening();
    return static_cast<jlong>(
        context->conversation.OnAsrFinal(ToString(env, text)));
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeTakeTranscript(
    JNIEnv* env, jobject, jlong handle) {
    auto* context = FromHandle(handle);
    if (context == nullptr) return env->NewStringUTF("");
    std::string transcript;
    {
        std::lock_guard<std::mutex> lock(context->transcriptMutex);
        transcript.swap(context->pendingTranscript);
    }
    return transcript.empty() ? env->NewStringUTF("") : ToJavaString(env, transcript);
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeCancelTurn(
    JNIEnv*, jobject, jlong handle) {
    if (auto* context = FromHandle(handle)) context->conversation.CancelActive();
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeQueueLocalReply(
    JNIEnv* env, jobject, jlong handle, jstring text) {
    if (auto* context = FromHandle(handle)) {
        context->conversation.QueueLocalReply(ToString(env, text));
    }
}
extern "C" JNIEXPORT jstring JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeTakeTtsRequest(
    JNIEnv* env, jobject /* thiz */, jlong handle) {
    auto* context = FromHandle(handle);
    if (context == nullptr) return env->NewStringUTF("");
    const auto speech = context->conversation.TakePendingSpeech();
    if (!speech.has_value()) return env->NewStringUTF("");
    std::ostringstream json;
    json << "{\"id\":" << speech->id << ",\"text\":\""
         << EscapeJson(speech->text) << "\"}";
    return ToJavaString(env, json.str());
}

extern "C" JNIEXPORT jint JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeGetAudioSessionId(
    JNIEnv* /* env */, jobject /* thiz */, jlong handle) {
    auto* context = FromHandle(handle);
    return context == nullptr ? 0 : context->audioCapture.GetSessionId();
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeSetTtsPlaybackActive(
    JNIEnv* /* env */, jobject /* thiz */, jlong handle, jboolean active,
    jboolean allowBargeIn) {
    auto* context = FromHandle(handle);
    if (context != nullptr) {
        context->bargeInCandidateSamples.store(0);
        context->bargeInEnabled.store(
            active == JNI_TRUE && allowBargeIn == JNI_TRUE);
        if (active == JNI_TRUE) context->pendingBargeIn.store(false);
        context->ttsPlaybackActive.store(active == JNI_TRUE);
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeConsumeBargeIn(
    JNIEnv* /* env */, jobject /* thiz */, jlong handle, jlong requestId) {
    auto* context = FromHandle(handle);
    if (context == nullptr || !context->pendingBargeIn.exchange(false)) {
        return JNI_FALSE;
    }
    return context->conversation.OnTtsInterrupted(
        static_cast<std::uint64_t>(requestId)) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeOnTtsStarted(
    JNIEnv* /* env */, jobject /* thiz */, jlong handle, jlong requestId) {
    auto* context = FromHandle(handle);
    return context != nullptr && context->conversation.OnTtsStarted(
        static_cast<std::uint64_t>(requestId)) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeOnTtsComplete(
    JNIEnv* /* env */, jobject /* thiz */, jlong handle, jlong requestId) {
    auto* context = FromHandle(handle);
    return context != nullptr && context->conversation.OnTtsComplete(
        static_cast<std::uint64_t>(requestId)) ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeOnTtsError(
    JNIEnv* env, jobject /* thiz */, jlong handle, jlong requestId,
    jstring error) {
    auto* context = FromHandle(handle);
    return context != nullptr && context->conversation.OnTtsError(
        static_cast<std::uint64_t>(requestId), ToString(env, error))
        ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeOnLlmChunk(
    JNIEnv* env, jobject /* thiz */, jlong handle, jlong requestId,
    jstring chunk) {
    auto* context = FromHandle(handle);
    return context != nullptr && context->conversation.OnLlmChunk(
        static_cast<std::uint64_t>(requestId), ToString(env, chunk))
        ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeOnLlmComplete(
    JNIEnv* env, jobject /* thiz */, jlong handle, jlong requestId,
    jstring response) {
    auto* context = FromHandle(handle);
    return context != nullptr && context->conversation.OnLlmComplete(
        static_cast<std::uint64_t>(requestId), ToString(env, response))
        ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeOnLlmError(
    JNIEnv* env, jobject /* thiz */, jlong handle, jlong requestId,
    jstring error) {
    auto* context = FromHandle(handle);
    return context != nullptr && context->conversation.OnLlmError(
        static_cast<std::uint64_t>(requestId), ToString(env, error))
        ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_nativeaiengine_MainActivity_nativeDestroy(
    JNIEnv* /* env */, jobject /* thiz */, jlong handle) {
    auto* context = FromHandle(handle);
    if (context == nullptr) {
        return;
    }
    context->audioCapture.Stop();
    context->conversation.Stop();
    context->engine.Shutdown();
    delete context;
    __android_log_print(ANDROID_LOG_INFO, kLogTag, "Shared C++ core released");
}
