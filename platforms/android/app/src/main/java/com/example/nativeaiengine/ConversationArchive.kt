package com.example.nativeaiengine

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

internal class ConversationArchive(context: Context) {
    private val preferences = context.getSharedPreferences("conversation", Context.MODE_PRIVATE)
    private val sessions = LinkedHashMap<String, Session>()
    var activeId: String = UUID.randomUUID().toString()
        private set

    data class Session(val id: String, val updatedAt: Long, val messages: String) {
        val title: String get() = JSONArray(messages).readMessages()
            .firstOrNull { it.first == "user" }?.second?.lineSequence()?.first()?.take(40).orEmpty()
    }

    init {
        val previous = preferences.getString("archive", null)
        if (previous != null) {
            runCatching {
                val archive = JSONObject(previous)
                val records = archive.getJSONArray("sessions")
                for (index in 0 until records.length()) {
                    val row = records.getJSONObject(index)
                    val session = Session(row.getString("id"), row.getLong("updatedAt"),
                        row.getJSONArray("messages").toString())
                    sessions[session.id] = session
                }
                activeId = archive.getString("active")
            }
        } else {
            val legacy = preferences.getString("messages", "[]").orEmpty()
            val messages = runCatching { JSONArray(legacy) }.getOrNull()
            if (messages != null && messages.length() > 0) save(messages.toString())
        }
    }

    fun activeMessages(): String = sessions[activeId]?.messages ?: "[]"
    fun list(): List<Session> = sessions.values.sortedByDescending { it.updatedAt }

    fun save(messages: String) {
        if (activeMessages() == messages) return
        sessions[activeId] = Session(activeId, System.currentTimeMillis(), messages)
        persist()
    }

    fun newConversation() {
        activeId = UUID.randomUUID().toString()
        persist()
    }

    fun select(id: String): Boolean {
        if (!sessions.containsKey(id)) return false
        activeId = id
        persist()
        return true
    }

    fun delete(id: String) {
        if (sessions.remove(id) == null) return
        if (id == activeId) activeId = UUID.randomUUID().toString()
        persist()
    }

    private fun persist() {
        val records = JSONArray()
        sessions.values.forEach {
            records.put(JSONObject().put("id", it.id).put("updatedAt", it.updatedAt)
                .put("messages", JSONArray(it.messages)))
        }
        val state = JSONObject().put("active", activeId).put("sessions", records)
        preferences.edit().putString("archive", state.toString()).remove("messages").apply()
    }
}
