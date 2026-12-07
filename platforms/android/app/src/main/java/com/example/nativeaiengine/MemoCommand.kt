package com.example.nativeaiengine

internal sealed interface MemoCommand {
    data class Create(val content: String) : MemoCommand
    data object ListAll : MemoCommand
    data object DeleteLast : MemoCommand
    data object ConfirmClear : MemoCommand
    data object RequestClear : MemoCommand
}

// Matches the high-confidence commands in the HarmonyOS MemoParser.
internal object MemoParser {
    private val punctuation = Regex("[，。！？、,.!?；;：:\\s]")
    private val create = Regex(
        "^(?:请)?(?:帮我)?(?:记一下|记下|记录一下|添加备忘|新建备忘)[，,:：\\s]*(.*)$",
        RegexOption.DOT_MATCHES_ALL
    )
    private val trailingPunctuation = Regex("[。！？.!?]+$")
    private val list = Regex(
        "^(?:(?:查看|查询|打开|看看|看一下|看下|看)?(?:我的|全部|所有)?" +
            "(?:备忘录|备忘|笔记)(?:列表|内容)?|我记了什么|我记过什么)$"
    )
    private val deleteLast = Regex("^(删除|取消)(最近|上一条|刚才)的?(备忘录|备忘|笔记)$")
    private val clear = Regex("^(清空|删除)(全部|所有)(备忘录|备忘|笔记)$")

    fun parse(input: String): MemoCommand? {
        val raw = input.trim()
        val compact = raw.replace(punctuation, "")
        return when {
            list.matches(compact) -> MemoCommand.ListAll
            deleteLast.matches(compact) -> MemoCommand.DeleteLast
            compact.startsWith("确认") && clear.matches(compact.removePrefix("确认")) ->
                MemoCommand.ConfirmClear
            clear.matches(compact) -> MemoCommand.RequestClear
            else -> create.matchEntire(raw)?.let {
                MemoCommand.Create(it.groupValues[1].replace(trailingPunctuation, "").trim())
            }
        }
    }
}
