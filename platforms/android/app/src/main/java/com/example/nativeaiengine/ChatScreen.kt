package com.example.nativeaiengine

import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.view.Gravity
import android.view.inputmethod.EditorInfo
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import org.json.JSONArray

internal class ChatScreen(context: Context) : LinearLayout(context) {
    val settings = button(R.string.chat_settings)
    val diagnostics = button(R.string.chat_diagnostics)
    val newChat = button(R.string.chat_new)
    val history = button(R.string.chat_history)
    val microphone = button(R.string.start_microphone, USER_MESSAGE)
    val memos = button(R.string.memo_title)
    val reminders = button(R.string.reminder_title)
    val retry = button(R.string.chat_retry).apply { visibility = GONE }
    val send = button(R.string.chat_send, ACCENT, Color.WHITE)
    val composer = EditText(context).apply {
        setSingleLine()
        imeOptions = EditorInfo.IME_ACTION_SEND
        setHint(R.string.chat_input_hint)
        textSize = 16f
    }
    val status = label(14f, ACCENT)
    private val transcript = label(14f, MUTED).apply { visibility = GONE }
    private val welcome = label(20f, INK).apply {
        setText(R.string.chat_welcome)
        setPadding(dp(14), dp(34), dp(14), dp(14))
    }
    private val messages = LinearLayout(context).apply { orientation = VERTICAL }
    private val streaming = bubble(false).apply { visibility = GONE }
    private val scroll = ScrollView(context).apply {
        isFillViewport = true
        addView(LinearLayout(context).apply {
            orientation = VERTICAL
            setPadding(dp(14), dp(6), dp(14), dp(12))
            addView(welcome)
            addView(messages)
            addView(streaming, bubbleLayout(false))
        })
    }
    private var renderedMessages = ""

    init {
        orientation = VERTICAL
        isFocusableInTouchMode = true
        setBackgroundColor(BACKGROUND)
        addView(LinearLayout(context).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(18), dp(6), dp(10), dp(6))
            addView(label(21f, INK).apply {
                setText(R.string.chat_title)
                setTypeface(typeface, Typeface.BOLD)
            }, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
            addView(newChat, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT)
                .apply { marginEnd = dp(6) })
            addView(history, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT)
                .apply { marginEnd = dp(6) })
            addView(settings, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT)
                .apply { marginEnd = dp(6) })
            addView(diagnostics)
        })
        addView(scroll, LayoutParams(LayoutParams.MATCH_PARENT, 0, 1f))
        addView(LinearLayout(context).apply {
            orientation = VERTICAL
            setPadding(dp(14), dp(8), dp(14), dp(10))
            setBackgroundColor(Color.WHITE)
            addView(status)
            addView(transcript)
            addView(retry)
            addView(LinearLayout(context).apply {
                gravity = Gravity.CENTER_VERTICAL
                addView(composer, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
                addView(send)
            })
            addView(LinearLayout(context).apply {
                addView(microphone, LayoutParams(0, LayoutParams.WRAP_CONTENT, 1f))
                addView(memos, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT)
                    .apply { marginStart = dp(8) })
                addView(reminders, LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT)
                    .apply { marginStart = dp(8) })
            })
        })
    }

    fun showMessages(history: JSONArray, reply: String, recognized: String) {
        val followLatest = !scroll.canScrollVertically(1)
        val serialized = history.toString()
        val messagesChanged = renderedMessages != serialized
        if (messagesChanged) {
            renderedMessages = serialized
            messages.removeAllViews()
            for (index in 0 until history.length()) {
                val message = history.getJSONObject(index)
                val user = message.getString("role") == "user"
                messages.addView(bubble(user).apply {
                    text = message.getString("content")
                    setTextIsSelectable(true)
                }, bubbleLayout(user))
            }
            welcome.visibility = if (history.length() == 0) VISIBLE else GONE
        }
        val replyChanged = streaming.text.toString() != reply
        if (replyChanged) streaming.text = reply
        streaming.visibility = if (reply.isEmpty()) GONE else VISIBLE
        val transcriptText = if (recognized.isBlank()) "" else
            context.getString(R.string.chat_transcript, recognized)
        if (transcript.text.toString() != transcriptText) transcript.text = transcriptText
        transcript.visibility = if (transcriptText.isEmpty()) GONE else VISIBLE
        if (followLatest && (messagesChanged || replyChanged)) {
            scroll.post {
                val bottom = (scroll.getChildAt(0).height - scroll.height).coerceAtLeast(0)
                scroll.scrollTo(0, bottom)
            }
        }
    }

    private fun button(
        label: Int,
        fill: Int = CONTROL_BACKGROUND,
        textColor: Int = ACCENT
    ) = Button(context).apply {
        setText(label)
        isAllCaps = false
        minWidth = 0
        minimumWidth = 0
        minHeight = dp(48)
        stateListAnimator = null
        setPadding(dp(14), 0, dp(14), 0)
        setTextColor(textColor)
        background = RippleDrawable(
            ColorStateList.valueOf(0x22000000),
            rounded(fill, 12),
            null
        )
    }

    private fun label(size: Float, color: Int) = TextView(context).apply {
        textSize = size
        setTextColor(color)
    }

    private fun bubble(user: Boolean) = label(16f, INK).apply {
        setPadding(dp(14), dp(10), dp(14), dp(10))
        background = rounded(if (user) USER_MESSAGE else Color.WHITE, 16)
    }

    private fun rounded(color: Int, radius: Int) = GradientDrawable().apply {
        cornerRadius = dp(radius).toFloat()
        setColor(color)
    }

    private fun bubbleLayout(user: Boolean) =
        LayoutParams(LayoutParams.WRAP_CONTENT, LayoutParams.WRAP_CONTENT).apply {
            gravity = if (user) Gravity.END else Gravity.START
            marginStart = if (user) dp(42) else 0
            marginEnd = if (user) 0 else dp(42)
            bottomMargin = dp(10)
        }

    private fun dp(value: Int) = (value * resources.displayMetrics.density).toInt()

    private companion object {
        val BACKGROUND = Color.rgb(247, 250, 248)
        val ACCENT = Color.rgb(35, 112, 106)
        val INK = Color.rgb(31, 51, 47)
        val MUTED = Color.rgb(77, 100, 94)
        val USER_MESSAGE = Color.rgb(216, 239, 235)
        val CONTROL_BACKGROUND = Color.rgb(230, 243, 239)
    }
}
