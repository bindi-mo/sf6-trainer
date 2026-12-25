#ifndef HUD_OFFSET_H
#define HUD_OFFSET_H

// HUD要素の座標定義 (正規化済み 1920x1080 座標空間)
// タイマー左上を基準とした相対座標

namespace hud_offset
{
    constexpr int TIMER_TOP_X = 912;        // タイマーテンプレート左上の初期X座標
    constexpr int TIMER_TOP_Y = 45;         // タイマーテンプレート左上の初期Y座標
    constexpr int HP_GAUGE_P1 = -745;       // HPゲージ P1 Xオフセット (タイマー左上から)
    constexpr int HP_GAUGE_P2 = 133;        // HPゲージ P2 Xオフセット (タイマー左上から)
    constexpr int HP_GAUGE_Y = 15;          // HPゲージ Yオフセット (タイマー上端から)
    constexpr int DRIVE_GAUGE_P1 = -352;    // ドライブゲージ P1 Xオフセット (タイマー左上から)
    constexpr int DRIVE_GAUGE_P2 = 112;     // ドライブゲージ P2 Xオフセット (タイマー左上から)
    constexpr int DRIVE_GAUGE_Y = 65;       // ドライブゲージ Yオフセット (タイマー上端から)
    constexpr int CTRL_ICON_P1_X = -705;    // 操作タイプアイコン P1 Xオフセット
    constexpr int CTRL_ICON_P2_X = 765;     // 操作タイプアイコン P2 Xオフセット
    constexpr int CTRL_ICON_Y = -27;        // 操作タイプアイコン Yオフセット
    constexpr int CHAR_NAME_P1_X = -896;    // キャラ名 P1 Xオフセット
    constexpr int CHAR_NAME_P2_RIGHT = 994; // キャラ名 P2 右端Xオフセット
    constexpr int CHAR_NAME_Y = -18;        // キャラ名 Yオフセット
    constexpr int SA_NUMBER_Y = 963;        // SA数字「0」の初期Y座標 (絶対座標、1080基準)
    constexpr int SA_GAUGE_Y = 24;          // SAゲージ Yオフセット（数字「0」から +24 が SA ゲージ左上）
    constexpr int SA_GAUGE_FULL_Y = 17;     // SAゲージ FULL Yオフセット（数字「0」から +24 が SA ゲージ左上）
    constexpr int FRAME_METER_Y = 799;      // フレームメーター Y座標 (絶対座標)
    constexpr int ROUND_KNOCK_OUT_X = 620;
    constexpr int ROUND_KNOCK_OUT_Y = 345;
    constexpr int ROUND_TIME_OVER_X = 489;
    constexpr int ROUND_TIME_OVER_Y = 427;
    // FIGHT logo template origin and search margin (used for the round-start logo)
    constexpr int ROUND_FIGHT_X = 529;
    constexpr int ROUND_FIGHT_Y = 370;
    constexpr int ROUND_FIGHT_MARGIN = 50;
    // "WIN" / "WINS" overlay shown at match end.
    // A single search ROI centered between both layouts covers WIN (x=781)
    // and WINS (x=720) within margin 50 (searchable top-left x 700..800).
    constexpr int ROUND_MATCH_END_X = 750;
    constexpr int ROUND_MATCH_END_Y = 805;

    // Input history panel (normalized 1920x1080, measured from captured video).
    // 19 rows; the newest input is row 0 (top), older rows shift down.
    // Row Y is the top-left of the direction glyph: 233 + 34 * row_index.
    constexpr int INPUT_ROW_TOP_Y = 233;
    constexpr int INPUT_ROW_PITCH = 34;
    constexpr int INPUT_ROWS = 19;
    // P1 (left): counter (right-aligned) -> direction -> buttons
    constexpr int INPUT_P1_COUNTER_X0 = 30;
    constexpr int INPUT_P1_COUNTER_X1 = 84;
    constexpr int INPUT_P1_DIR_X0 = 85;
    constexpr int INPUT_P1_DIR_X1 = 124;
    constexpr int INPUT_P1_BTN_X0 = 122;
    constexpr int INPUT_P1_BTN_X1 = 190;
    // P2 (right): buttons -> direction -> counter (left-aligned)
    // Button badges (SP/DI/DP) reach x=1797, so the button ROI overlaps the
    // direction ROI by a few pixels.
    constexpr int INPUT_P2_BTN_X0 = 1722;
    constexpr int INPUT_P2_BTN_X1 = 1800;
    constexpr int INPUT_P2_DIR_X0 = 1796;
    constexpr int INPUT_P2_DIR_X1 = 1834;
    constexpr int INPUT_P2_COUNTER_X0 = 1836;
    constexpr int INPUT_P2_COUNTER_X1 = 1905;
}

#endif // HUD_OFFSET_H