package com.example.nativeaiengine

import android.util.Log
import org.json.JSONArray
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicLong

internal class LocalLlmClient {
    private val generation = AtomicLong(0)
    private val handle = nativeCreate()
    private var closed = false

    fun request(id: Long, model: File, messages: JSONArray, callback: LlmCallback) {
        cancel()
        val ticket = generation.get()
        val history = messages.readMessages()
        val revision = model.lastModified()
        executor.execute {
            if (generation.get() != ticket) return@execute
            val startedAt = System.nanoTime()
            try {
                val answer = nativeGenerate(
                    handle, model.absolutePath, revision,
                    history.map { it.first }.toTypedArray(), history.map { it.second }.toTypedArray()
                ) { token ->
                    val active = generation.get() == ticket
                    if (active) callback.onChunk(id, token)
                    active
                }
                if (generation.get() != ticket) return@execute
                if (answer.isNullOrBlank()) {
                    callback.onError(id, "GGUF model could not load or generate a response")
                } else {
                    Log.i(TAG, "Local request $id completed in ${(System.nanoTime() - startedAt) / 1_000_000} ms")
                    callback.onComplete(id, answer)
                }
            } catch (error: Exception) {
                if (generation.get() == ticket) callback.onError(id, error.message.orEmpty())
            }
        }
    }

    fun cancel() {
        if (closed) return
        generation.incrementAndGet()
        nativeCancel(handle)
    }

    fun close() {
        if (closed) return
        cancel()
        closed = true
        executor.execute { nativeDestroy(handle) }
    }

    private fun interface TokenSink {
        fun accept(token: String): Boolean
    }

    private external fun nativeCreate(): Long
    private external fun nativeCancel(handle: Long)
    private external fun nativeDestroy(handle: Long)
    private external fun nativeGenerate(
        handle: Long, modelPath: String, revision: Long, roles: Array<String>,
        contents: Array<String>, sink: TokenSink
    ): String?

    private companion object {
        const val TAG = "NativeAILocal"
        val executor = Executors.newSingleThreadExecutor()
    }
}

internal fun JSONArray.readMessages(): List<Pair<String, String>> =
    (0 until length()).mapNotNull { index ->
        val message = optJSONObject(index) ?: return@mapNotNull null
        val role = message.optString("role")
        val content = message.optString("content")
        if ((role == "user" || role == "assistant") && content.isNotBlank()) role to content
        else null
    }
