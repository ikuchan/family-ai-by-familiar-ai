package jp.paju.core

import java.io.File
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** 声の書き起こしから、機体へ送る言葉を選ぶ（課題9 端-c c3・§7.4「会話が続くあいだ」）。 */
class ListenTest {
    private val names = listOf("パジュ")

    @Test
    fun sendsWhatStartsWithTheName() {
        val ear = Listen()
        assertEquals("パジュ、明日の天気は？", ear.heard(" パジュ、明日の天気は？ ", names, Screen.FREE, 0))
    }

    @Test
    fun doesNotSendTalkThatIsNotToPaju() {
        val ear = Listen()
        assertNull(ear.heard("明日の天気は？", names, Screen.FREE, 0))
        assertNull(ear.heard("ねえパジュ", names, Screen.FREE, 0))
    }

    @Test
    fun theNameAloneWaitsForTheWordsThatFollow() {
        val ear = Listen()
        assertNull(ear.heard("パジュ", names, Screen.FREE, 0))
        // 呼んだあとの最初の言葉は、名前を付けて送る（機体が、名前で呼ばれた言葉として受ける・2026-12-12）
        assertEquals("パジュ、明日の天気は？", ear.heard("明日の天気は？", names, Screen.FREE, 9_000))
    }

    @Test
    fun theWaitEndsAfterTheMachineWindow() {
        val ear = Listen()
        assertNull(ear.heard("パジュ", names, Screen.FREE, 0))
        assertNull(ear.heard("明日の天気は？", names, Screen.FREE, Listen.WINDOW_MS))
    }

    @Test
    fun talkGoesOnWithoutTheNameAfterAReply() {
        val ear = Listen()
        ear.replied(100_000)
        assertEquals("それでね", ear.heard("それでね", names, Screen.FREE, 105_000))
        ear.sent(105_000, named = false) // 送れた言葉も、返事を待つあいだは会話を延ばす
        assertEquals("あとね", ear.heard("あとね", names, Screen.FREE, 114_000))
        assertNull(ear.heard("おやすみ", names, Screen.FREE, 125_000))
    }

    @Test
    fun wordsNotSentDoNotKeepTheTalkGoing() {
        val ear = Listen()
        assertEquals("パジュ、調べて", ear.heard("パジュ、調べて", names, Screen.FREE, 0))
        // 送れなかった（長すぎた・切れていた）ので sent を呼ばない。名前なしの声は送らない
        assertNull(ear.heard("それでね", names, Screen.FREE, 1_000))
    }

    @Test
    fun whileWaitingOnlyTheWordsRightAfterTheLastSendAreSent() {
        // 返事を待つあいだのそばの話し声（テレビ・家族どうし）を送り続けない
        val ear = Listen()
        assertEquals("パジュ、調べて", ear.heard("パジュ、調べて", names, Screen.FREE, 0))
        ear.sent(0, named = true)
        assertEquals("やっぱり明日の", ear.heard("やっぱり明日の", names, Screen.WAITING, 5_000))
        assertNull(ear.heard("それでさ", names, Screen.WAITING, 60_000))
    }

    @Test
    fun cuttingEndsTheTalk() {
        val ear = Listen()
        ear.replied(0)
        ear.cut() // 切れた・グレーになった（声を聞かないうちに）
        assertNull(ear.heard("それでね", names, Screen.FREE, 4_000))
    }

    @Test
    fun nothingIsSentWhenPajuCannotTalk() {
        val ear = Listen()
        ear.replied(0)
        assertNull(ear.heard("パジュ、おはよう", names, Screen.BUSY, 1_000))
        assertNull(ear.heard("パジュ、おはよう", names, Screen.OFFLINE, 1_000))
        // グレーのあいだに会話は切れる。話せるようになっても、名前なしの声は送らない
        assertNull(ear.heard("それでね", names, Screen.FREE, 2_000))
    }

    @Test
    fun theNameRepeatedIsNotSentEvenInTheConversation() {
        val ear = Listen()
        ear.replied(0)
        assertNull(ear.heard("パジュパジュ", names, Screen.FREE, 1_000))
        assertNull(ear.heard("  ", names, Screen.FREE, 1_000))
    }

    @Test
    fun theWindowIsAsLongAsTheMachineWindow() {
        @Suppress("UNCHECKED_CAST")
        val wire = Json.parse(File(System.getProperty("paju.wire")).readText()) as Map<String, Any?>
        assertEquals((wire["window_sec"] as Double * 1000).toLong(), Listen.WINDOW_MS)
    }

    // 返事の声（端-c c5）。端末がパジュの声を鳴らすあいだは聞かない（自分の声を言葉として送らない）。会話が続くあいだは、
    // 声の送り終わり（closed）ではなく、鳴り終わりから数える。

    @Test
    fun hearsNothingWhilePajuSpeaks() {
        val ear = Listen()
        ear.replied(0)
        ear.speaking()
        assertNull(ear.heard("明日はどう？", names, Screen.FREE, 1_000))
        assertNull(ear.heard("パジュ、明日はどう？", names, Screen.FREE, 1_000))
    }

    @Test
    fun theTalkGoesOnFromTheEndOfTheVoice() {
        val ear = Listen()
        ear.replied(0)
        ear.speaking()
        ear.closed(1_000) // 声を鳴らしているあいだに届いた closed
        ear.spoke(30_000) // 長い声が鳴り終わった
        assertEquals("明日は？", ear.heard("明日は？", names, Screen.FREE, 39_000))
        assertNull(ear.heard("明日は？", names, Screen.FREE, 40_000))
    }

    @Test
    fun aVoiceCutByTheLinkDoesNotReopenTheTalk() {
        val ear = Listen()
        ear.replied(0)
        ear.speaking()
        ear.cut() // 切れた
        ear.spoke(1_000) // 切れて止めた声の、鳴り終わりの知らせ
        assertNull(ear.heard("明日は？", names, Screen.FREE, 2_000))
        assertEquals("パジュ、明日は？", ear.heard("パジュ、明日は？", names, Screen.FREE, 2_000))
    }

    @Test
    fun anEndWithoutAVoiceChangesNothing() {
        val ear = Listen()
        ear.spoke(0)
        assertNull(ear.heard("明日は？", names, Screen.FREE, 1_000))
    }

    @Test
    fun openForTellsHowLongNamelessWordsAreStillSent() {
        // 背景の色（名前なしで話せる・呼びかけが要る）に使う。名前なしの言葉を送るあいだと同じでなければならない
        val ear = Listen()
        assertEquals(0L, ear.openFor(0)) // はじめは呼びかけが要る
        ear.heard("パジュ", names, Screen.FREE, 1_000) // 名前だけ
        assertEquals(Listen.WINDOW_MS - 500, ear.openFor(1_500))
        assertEquals(0L, ear.openFor(1_000 + Listen.WINDOW_MS)) // 切れたら呼びかけが要る
        ear.sent(20_000, named = true)
        ear.speaking() // 声を鳴らすあいだは、名前なしの言葉を送らない
        assertEquals(0L, ear.openFor(21_000))
        ear.spoke(22_000)
        assertEquals(Listen.WINDOW_MS, ear.openFor(22_000))
        ear.cut()
        assertEquals(0L, ear.openFor(22_000))
    }

    @Test
    fun theCallButtonIsLikeSayingTheNameAlone() {
        val ear = Listen()
        assertNull(ear.heard("明日は？", names, Screen.FREE, 0)) // 呼ぶ前は、名前の無い言葉を送らない
        ear.called(1_000) // 「話す」ボタン
        assertEquals("パジュ、明日は？", ear.heard("明日は？", names, Screen.FREE, 2_000)) // 最初の言葉は名前を付ける
        assertEquals("それと明後日は？", ear.heard("それと明後日は？", names, Screen.FREE, 3_000)) // 続きは付けない
        assertEquals(Listen.WINDOW_MS - 1_000, ear.openFor(2_000))
        assertNull(ear.heard("明日は？", names, Screen.FREE, 1_000 + Listen.WINDOW_MS)) // 10 秒たてば、また呼ぶ
    }

    @Test
    fun aCallThatWasNotUsedDoesNotNameLaterWords() {
        val ear = Listen()
        ear.called(0) // 押したが何も言わなかった
        ear.replied(20_000) // 前に送った言葉の返事で、会話が開き直った
        assertEquals("それでさ", ear.heard("それでさ", names, Screen.FREE, 21_000)) // 呼んだ最初の言葉ではない
    }

    // パジュが黙ることにした言葉（返事の無いまま閉じた）では、会話を延ばさない（出-fd・2026-12-30 本人の決定）。

    @Test
    fun wordsPajuStayedSilentOnDoNotKeepTheTalkGoing() {
        val ear = Listen()
        ear.replied(0)
        ear.closed(0)
        assertEquals("ごはんだよ", ear.heard("ごはんだよ", names, Screen.FREE, 4_000)) // 返事のすぐあとの周りの話
        ear.sent(4_000, named = false)
        ear.closed(6_000) // パジュは黙った
        assertEquals("いま行く", ear.heard("いま行く", names, Screen.FREE, 9_000)) // まだ返事から 10 秒の中
        ear.sent(9_000, named = false)
        ear.closed(11_000)
        assertEquals(0L, ear.openFor(11_000))
        assertNull(ear.heard("早くして", names, Screen.FREE, 11_000)) // 返事から 10 秒で切れる
    }

    @Test
    fun wordsPajuAnsweredKeepTheTalkGoing() {
        val ear = Listen()
        ear.replied(0)
        ear.closed(0)
        ear.sent(9_000, named = false) // 「もう一度言って」
        ear.replied(12_000)
        ear.closed(13_000)
        assertEquals("それでね", ear.heard("それでね", names, Screen.FREE, 22_000))
        ear.sent(22_000, named = false)
        ear.closed(24_000) // 次の言葉には黙った（前の返事を、この言葉の返事と数えない）
        assertNull(ear.heard("ねえ", names, Screen.FREE, 24_000))
    }

    @Test
    fun aNamedCallStaysOpenEvenIfPajuWasSilent() {
        // 「パジュ、えっと」で黙っても、続けて言う言葉は名前なしで届く
        val ear = Listen()
        ear.sent(0, named = true)
        ear.closed(2_000)
        assertEquals("明日の天気は？", ear.heard("明日の天気は？", names, Screen.FREE, 9_000))
        assertNull(ear.heard("明日の天気は？", names, Screen.FREE, 10_000))
    }

    @Test
    fun anEarlierAnswerIsNotCountedForTheNewWords() {
        val ear = Listen()
        ear.replied(0) // 返事の closed が届く前に、次の言葉を送った
        ear.sent(9_000, named = false)
        ear.closed(10_000)
        assertEquals(0L, ear.openFor(10_000))
    }

    @Test
    fun refusedWordsDoNotKeepTheTalkGoing() {
        val ear = Listen()
        ear.replied(0)
        ear.closed(0)
        ear.sent(9_000, named = false)
        ear.refused() // 機体が断った（黙っているよう頼まれているなど）
        assertEquals(0L, ear.openFor(10_000))
    }
}
