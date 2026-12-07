package com.example.nativeaiengine

import android.content.Context
import android.os.SystemClock

internal class MemoSkill(private val context: Context, private val store: AndroidMemoStore) {
    private var confirmUntil = 0L

    fun cancelConfirmation() {
        confirmUntil = 0L
    }

    fun execute(command: MemoCommand, reply: (String) -> Unit) {
        when (command) {
            is MemoCommand.Create -> when {
                command.content.isBlank() -> reply(context.getString(R.string.memo_missing_content))
                command.content.length > 500 -> reply(context.getString(R.string.memo_too_long))
                else -> store.add(command.content) {
                    reply(context.getString(if (it.isSuccess) R.string.memo_saved else R.string.memo_error))
                }
            }
            MemoCommand.ListAll -> store.list { result ->
                reply(result.fold(
                    onSuccess = { records ->
                        if (records.isEmpty()) context.getString(R.string.memo_empty)
                        else context.resources.getQuantityString(
                            R.plurals.memo_list_count, records.size, records.size
                        )
                    },
                    onFailure = { context.getString(R.string.memo_error) }
                ))
            }
            MemoCommand.DeleteLast -> store.delete(null) { result ->
                reply(context.getString(result.fold(
                    onSuccess = { if (it) R.string.memo_deleted else R.string.memo_empty },
                    onFailure = { R.string.memo_error }
                )))
            }
            MemoCommand.RequestClear -> {
                confirmUntil = SystemClock.elapsedRealtime() + CLEAR_CONFIRMATION_MS
                reply(context.getString(R.string.memo_confirm_hint))
            }
            MemoCommand.ConfirmClear -> {
                val allowed = confirmUntil > 0L && SystemClock.elapsedRealtime() <= confirmUntil
                cancelConfirmation()
                if (!allowed) reply(context.getString(R.string.memo_confirm_expired))
                else store.clear {
                    reply(context.getString(if (it.isSuccess) R.string.memo_cleared else R.string.memo_error))
                }
            }
        }
    }

    private companion object {
        const val CLEAR_CONFIRMATION_MS = 15_000L
    }
}
