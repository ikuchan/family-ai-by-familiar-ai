package jp.paju.core

import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

/** 端末の位置から、言葉に添える居場所を作る（パジュのアプリ・2026-12-13 本人「こちらで作ったアプリも、位置情報を渡す作りに」）。 */
class PlaceTest {
    @Test
    fun aFreshFixBecomesAPlace() {
        assertEquals(Place(35.6812, 139.7671), Place.of(35.6812, 139.7671, ageMs = 0))
        assertEquals(Place(35.6812, 139.7671), Place.of(35.6812, 139.7671, ageMs = Place.FRESH_MS))
    }

    @Test
    fun anOldFixIsNotSent() {
        // 古い位置を、いまの居場所として送らない（家の外へ持ち出したタブレットが、前の場所を言わないように）
        assertNull(Place.of(35.6812, 139.7671, ageMs = Place.FRESH_MS + 1))
        assertNull(Place.of(35.6812, 139.7671, ageMs = -1)) // 時計が戻ったなど、測れない古さも送らない
    }
}
