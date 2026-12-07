package com.example.nativeaiengine

internal sealed interface ReminderCommand {
    data class Create(val seconds: Long, val content: String) : ReminderCommand
    data object ListAll : ReminderCommand
    data object CancelLast : ReminderCommand
}

internal object ReminderParser {
    private val create = Regex(
        "^(?:请)?(?:帮我)?([0-9零〇一二两三四五六七八九十百]+)\\s*" +
            "(秒钟?|分钟?|小时)\\s*后[，,:：\\s]*(?:提醒我|叫我|通知我)[，,:：\\s]*(.*)$",
        RegexOption.DOT_MATCHES_ALL
    )
    private val compact = Regex("[，。！？、,.!?；;：:\\s]")
    private val list = Regex("^(?:(?:查看|查询|列出|看看|看)?(?:我的|当前|所有)?提醒(?:列表|事项|任务)?|我有(?:什么|哪些|几个)提醒)$")
    private val cancel = Regex("^(?:取消|删除)(?:最近|上一条|上一个|刚才)的?提醒$")
    private val digits = "零一二三四五六七八九"

    fun parse(text: String): ReminderCommand? {
        val normalized = text.replace(compact, "")
        if (list.matches(normalized)) return ReminderCommand.ListAll
        if (cancel.matches(normalized)) return ReminderCommand.CancelLast
        val match = create.matchEntire(text.trim()) ?: return null
        val amount = number(match.groupValues[1]) ?: 0L
        val multiplier = when (match.groupValues[2].first()) {
            '小' -> 3600L
            '分' -> 60L
            else -> 1L
        }
        val seconds = if (amount > Long.MAX_VALUE / multiplier) Long.MAX_VALUE else amount * multiplier
        val content = match.groupValues[3].trim().trimEnd('。', '！', '？', '.', '!', '?').trim()
        return ReminderCommand.Create(seconds, content)
    }

    private fun number(raw: String): Long? {
        raw.toLongOrNull()?.let { return it }
        val chinese = raw.replace('两', '二').replace('〇', '零')
        var total = 0L
        var pending = 0L
        var previousUnit = 1000L
        for (character in chinese) {
            val digit = digits.indexOf(character)
            if (digit >= 0) {
                if (pending > (Long.MAX_VALUE - digit) / 10) return Long.MAX_VALUE
                pending = pending * 10 + digit
                continue
            }
            val unit = when (character) { '百' -> 100L; '十' -> 10L; else -> return null }
            if (unit >= previousUnit || pending > 9L) return null
            total += (if (pending == 0L) 1L else pending) * unit
            pending = 0L
            previousUnit = unit
        }
        if (pending > Long.MAX_VALUE - total) return Long.MAX_VALUE
        return total + pending
    }
}
