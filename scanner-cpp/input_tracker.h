#pragma once

#include "scanner_api.h"
#include "template_entry.h"
#include "char_names.h"
#include <opencv2/core.hpp>
#include <map>
#include <string>
#include <vector>
#include <cstdint>
#include <memory>

namespace st6
{

    // テンプレートマッチング結果
    struct GlyphMatch
    {
        std::string label;  // テンプレートラベル（例: "6", "LP", "L" など）
        double confidence;  // マッチング信頼度 (0.0-1.0)
        cv::Point location; // マッチ位置（ROI内座標）
    };

    // 入力履歴の1行の読み取り結果
    struct InputRow
    {
        int row_index;                      // 0 = 最新の入力行
        std::vector<GlyphMatch> directions; // 方向キーマッチ結果（ニュートラルは "5"）
        std::vector<GlyphMatch> buttons;    // ボタンマッチ結果
        int counter_value;                  // 画面のカウンター値（-1=未検出）
        bool valid;                         // 行が有効か
    };

    // 操作系判定結果
    struct ControlTypeResult
    {
        std::string control_type; // "classic" / "modern" / ""
        double confidence;        // 判定信頼度
        bool resolved;            // 判定完了フラグ
        cv::Point location;       // アイコン検出位置（ROI内座標）
    };

    // 1つの入力状態（画面の入力履歴の1行に対応）を追跡した結果
    struct InputEventRecord
    {
        std::string player;                // "P1" / "P2"
        int frame_start = 0;               // この入力状態が始まったフレーム
        int frame_end = -1;                // 最後に画面上にあったフレーム
        int hold_frames = 0;               // 保持フレーム数（画面のカウンター優先）
        int counter_value = -1;            // 最後に読んだ画面のカウンター値
        std::vector<std::string> directions; // 昇順ソート済み
        std::vector<std::string> buttons;    // 昇順ソート済み
    };

    // 入力履歴追跡器
    class InputTracker
    {
    public:
        InputTracker();
        ~InputTracker();

        // テンプレートパスを設定（キャッシュをクリアする）
        void set_template_pack_path(const std::string &path);

        // テンプレートを初期化時に1回読み込んでキャッシュする
        void init_templates();

        // 操作系（classic/modern）を判定（1回のみ実行）
        // player: "P1" または "P2" - プレイヤーごとに画面左右の領域を検索
        // anchor_pos: upper_timer_top_edge アンカーの絶対座標
        ControlTypeResult resolve_control_type(const cv::Mat &frame, double threshold, const std::string &player, const cv::Point &anchor_pos);

        // 操作系を設定（resolve_control_type の結果を保存）
        void set_control_type(const std::string &player, const std::string &control_type);

        // 操作系バッジ位置オフセットを設定 (upper_timer_top_edge アンカー基準)
        void set_control_icon_offset(const std::string &player, int offset_x, int offset_y);

        // 操作系バッジ位置オフセットを取得
        cv::Point get_control_icon_offset(const std::string &player) const;

        // upper_timer_top_edge アンカー位置を設定 (絶対座標)
        void set_anchor_position(const cv::Point &pos);

        // 最新行（row 0）の入力履歴を読み取る
        // frame は正規化済み 1920x1080 を想定（異なるサイズはリサイズする）
        InputRow read_input_row(const cv::Mat &frame, const std::string &player);

        // 最新行（row 0）を P1/P2 について読み、入力状態の変化からイベントを確定する。
        // 確定したイベントを completed に追加する。進行中のイベントは current_event() で取得できる。
        void update_input_events(const cv::Mat &frame, int frame_number,
                                 std::vector<InputEventRecord> &completed);

        // 進行中のイベントを取得（無ければ nullptr）
        const InputEventRecord *current_event(const std::string &player) const;

        // 設定値
        double input_glyph_threshold = 0.60;
        double button_glyph_threshold = 0.55;
        double counter_digit_min_score = 0.45;

    private:
        struct PlayerState
        {
            bool has_active = false;
            InputEventRecord active;
            int last_counter = -1;
        };

        std::string template_pack_path_;

        // テンプレートキャッシュ (subdir/name -> テンプレートエントリ)
        // 読み込み失敗も空エントリとしてキャッシュする
        std::map<std::string, TemplateEntry> template_cache_;
        bool templates_initialized_;

        // 方向照合のキャッシュ（プレイヤーごと、二値化画像が同一なら再利用）
        struct DirectionCacheEntry
        {
            cv::Mat bin;
            double threshold = 0.0;
            std::vector<GlyphMatch> result;
            bool valid = false;
        };
        std::map<std::string, DirectionCacheEntry> direction_cache_;

        // ボタン用の前処理済みテンプレート（色テンプレートのサブディレクトリごと）
        struct ButtonTemplateEntry
        {
            std::string name;
            int w = 0;
            int h = 0;
            std::vector<float> tprime; // 平均除去済みテンプレート (w*h*3)
            double norm = 0.0;
        };
        struct ButtonTemplateSet
        {
            bool fallback = false;
            std::vector<ButtonTemplateEntry> templates;
        };
        std::map<std::string, ButtonTemplateSet> button_templates_;

        // 方向テンプレートの前処理済みデータ（初回のみ構築）
        struct DirectionTemplateEntry
        {
            std::string name;
            int w = 0;
            int h = 0;
            int tsum = 0;
            std::vector<uint64_t> row_masks; // 図形画素の行ビットマスク
        };
        std::vector<DirectionTemplateEntry> direction_templates_;
        bool direction_templates_loaded_ = false;

        // カウンター用の正規化済み数字テンプレート（初回のみ構築）
        struct CounterDigitTemplate
        {
            std::string name;
            std::vector<float> tprime; // 平均除去済みテンプレート (16x24)
            double norm = 0.0;
        };
        std::vector<CounterDigitTemplate> counter_digits_;
        bool counter_digits_loaded_ = false;

        // 操作系（プレイヤーごと）
        std::string control_type_p1_;
        std::string control_type_p2_;

        // 操作系バッジ位置オフセット (upper_timer_top_edge アンカー基準)
        cv::Point control_icon_offset_p1_;
        cv::Point control_icon_offset_p2_;
        bool control_icon_offset_set_p1_;
        bool control_icon_offset_set_p2_;

        // upper_timer_top_edge アンカー位置 (絶対座標)
        cv::Point anchor_position_;
        bool anchor_position_set_;

        // 入力イベント追跡状態（プレイヤーごとに独立）
        PlayerState state_p1_;
        PlayerState state_p2_;

        // テンプレート画像を読み込み (キャッシュから取得、失敗もキャッシュ)
        TemplateEntry load_template(const std::string &subdir, const std::string &name);

        // テンプレートマッチングを実行（ROI 全体から、重複を NMS で除去して返す）
        std::vector<GlyphMatch> match_templates(const cv::Mat &roi,
                                                const std::string &subdir,
                                                double threshold);

        // 方向キーテンプレートをマッチング
        std::vector<GlyphMatch> match_directions(const cv::Mat &roi, double threshold,
                                                 const std::string &cache_key);

        // ボタンテンプレートをマッチング（操作系に応じて classic/modern を選択）
        std::vector<GlyphMatch> match_buttons(const cv::Mat &roi, double threshold,
                                              const std::string &control_type,
                                              const std::string &player);

        // カウンター値を読み取り（数字テンプレート使用）
        int read_counter(const cv::Mat &roi);

        // Convert image to per-pixel max channel brightness and enhance local contrast via CLAHE.
        cv::Mat toMaxChannelAndClahe(const cv::Mat &src);

        // 操作系バッジを検出 (anchor_pos: upper_timer_top_edge アンカー位置)
        ControlTypeResult detect_control_badge(const cv::Mat &frame, double threshold, const std::string &player, const cv::Point &anchor_pos);

        // 1プレイヤー分のイベント更新
        void update_player(PlayerState &state, const std::string &player,
                           const cv::Mat &frame, int frame_number,
                           std::vector<InputEventRecord> &completed);
    };

} // namespace st6
