#ifndef SA_GAUGE_H
#define SA_GAUGE_H

#include "scanner_api.h"
#include "template_entry.h"
#include "char_names.h"
#include <opencv2/core.hpp>
#include <map>
#include <string>
#include <vector>

namespace sf6
{

    // SA gauge ROIs in canonical 1920x1080 coordinates.
    constexpr int SA_GAUGE_P1_X = 148;
    constexpr int SA_GAUGE_P2_X = 1516;
    constexpr int SA_GAUGE_WIDTH = 255;
    constexpr int SA_GAUGE_HEIGHT = 37;
    constexpr int SA_GAUGE_FULL_P1_X = 146;
    constexpr int SA_GAUGE_FULL_P2_X = 1514;
    constexpr int SA_GAUGE_FULL_WIDTH = 255;
    constexpr int SA_GAUGE_FULL_HEIGHT = 37;
    constexpr int SA_NUMBER_P1_X = 82;
    constexpr int SA_NUMBER_P2_X = 1760;
    constexpr int SA_NUMBER_WIDTH = 76;
    constexpr int SA_NUMBER_HEIGHT = 67;

    // SAゲージ検出結果（簡素化: value と level のみ必須）
    struct SaGaugeReading
    {
        double value;       // 0.0-1.0 (正規化済みゲージ残量 = 三角形充填率)
        double confidence;  // 検出信頼度 (0.0-1.0)
        bool occluded;      // ゲージが遮蔽/不明瞭か
        int level;          // 数値段階 (0/1/2/3、CA は 4)
        double number_conf; // 数値テンプレートマッチングの信頼度
    };

    // SAゲージ設定（輝度ベースなので HSV 範囲は不要）
    struct SaGaugeConfig
    {
        int occluded_threshold = 10; // ゲージ遮蔽判定閾値 (ピクセル数)
        double min_confidence = 0.3; // 最小信頼度

        // 数値テンプレートマッチング設定
        std::string template_pack_path;     // テンプレートパックルート
        double number_threshold = 0.7;      // 数値マッチ閾値 (既定 0.75)
        int number_latch_frames = 3;        // 数値確定に必要な連続フレーム数 (既定 3)
        int ca_level = 4;                   // CA を表す数値 (既定 4)
        int number_roi_pad_x = 8;           // 数値 ROI の左右拡張ピクセル (既定 8)
    };

    // 三角形ゲージの幾何パラメータ（内部用）
    struct TriangleGaugeGeometry
    {
        int width = SA_GAUGE_WIDTH;   // 255
        int height = SA_GAUGE_HEIGHT; // 37
        double center_y = 0.0;        // 三角形の中心Y（ROI内相対座標）
        double half_height = 0.0;     // 中心から上下への半分の高さ

        TriangleGaugeGeometry()
        {
            center_y = height * 0.5;    // 18.5
            half_height = height * 0.5; // 18.5
        }

        // 指定した x 座標での三角形の垂直範囲を取得 [y_top, y_bottom)
        // is_p1=true: 左が頂点（x=0 で高さ0）、右が底辺（x=width で最大高さ）→ 左から右へ充填
        // is_p1=false: 右が頂点（x=width で高さ0）、左が底辺（x=0 で最大高さ）→ 右から左へ充填
        void get_vertical_range(int x, bool is_p1, int &y_top, int &y_bottom) const
        {
            double t = static_cast<double>(x) / static_cast<double>(width); // 0.0 - 1.0
            double h_at_x;
            if (is_p1)
            {
                // P1: 左から右へ充填。x=0 で高さ0、x=width で最大高さ
                h_at_x = half_height * 2.0 * t; // 0.0 から height まで線形
            }
            else
            {
                // P2: 右から左へ充填。x=0 で最大高さ、x=width で高さ0
                h_at_x = half_height * 2.0 * (1.0 - t); // height から 0.0 まで線形
            }

            double y_c = center_y;
            y_top = static_cast<int>(std::floor(y_c - h_at_x * 0.5));
            y_bottom = static_cast<int>(std::ceil(y_c + h_at_x * 0.5));
            y_top = std::max(0, y_top);
            y_bottom = std::min(height, y_bottom);
        }
    };

    // SAゲージ検出器（輝度ベース + 数値テンプレートマッチング）
    class SaGaugeDetector
    {
    public:
        SaGaugeDetector();
        ~SaGaugeDetector();

        // 設定を適用
        void set_config(const SaGaugeConfig &cfg);

        // 設定を取得 (外部からの上書き用)
        SaGaugeConfig &config() { return config_; }
        const SaGaugeConfig &config() const { return config_; }

        // テンプレートパックから数値テンプレートを読み込む
        bool initialize(const std::string &template_pack_path);

        // ラウンド切り替え時に状態をリセット
        void reset();

        // フレームからSAゲージを読み取り (canonical 1920x1080 想定)
        // bottom_y: キャリブレーション由来の lower SA バー Y 座標
        void detect(const cv::Mat &frame,
                    int bottom_y,
                    SaGaugeReading &out_p1,
                    SaGaugeReading &out_p2);

    private:
        struct NumberTemplateStats
        {
            double mean = 0.0;
            double norm = 0.0;
            bool flat = false;
        };

        SaGaugeConfig config_;

        // 数値テンプレートキャッシュ (level -> テンプレートエントリ)
        // level: 0,1,2,3 と CA(=config_.ca_level)
        std::map<int, TemplateEntry> number_templates_;
        std::map<int, NumberTemplateStats> number_template_stats_;
        bool templates_initialized_;

        // Scratch buffers for single-row NCC matching of SA number ROIs
        std::vector<double> ncc_col_sum_;
        std::vector<double> ncc_col_sq_;
        std::vector<double> ncc_pref_sum_;
        std::vector<double> ncc_pref_sq_;

        // ラッチ用状態 (P1/P2)
        int latch_level_[2];
        int latch_count_[2];

        // 前回のゲージ値（変化検知用）
        double prev_value_[2];

        // 数値テンプレートマッチングが必要か（変化検知時に true）
        bool need_number_match_[2];

        // 数値マッチング継続フレーム数
        int number_match_frames_[2];

        // Last successful horizontal match offset of the SA number template.
        int number_match_x_[2];

        // レベル遷移時に、信頼度の低い「ゼロ」の読み取り値が
        // 影響しないようにするための、残りのフレーム数。
        int transition_hold_[2];

        // 数値 ROI からテンプレートマッチングで level を読み取る
        // 戻り値: 確定 level (0-4)、-1 は未検出
        int read_number(const cv::Mat &roi_gray, double &out_conf, int player_index);

        // Build column sum/sq prefix arrays for the current grayscale ROI.
        void prepare_number_roi_stats(const cv::Mat &roi_gray);

        // Specialized TM_CCOEFF_NORMED for templates whose height equals the
        // ROI height (result matrix has one row). Returns the best offset in
        // [lo, hi] and its normalized score.
        bool match_number_template_row(const cv::Mat &roi_gray,
                                       const cv::Mat &tmpl,
                                       const NumberTemplateStats &stats,
                                       int lo, int hi,
                                       int &match_x,
                                       double &match_val) const;

        // 数値 level をラッチして確定値を返す
        int apply_latch(int player_index, int raw_level);
    };

} // namespace sf6

#endif // SA_GAUGE_H