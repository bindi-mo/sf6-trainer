#ifndef ATTACK_PANEL_H
#define ATTACK_PANEL_H

#include <opencv2/core.hpp>
#include <array>
#include <string>
#include <vector>

namespace sf6
{
    // Center attack-data panel ("Damage" / "Combo Damage" rows).
    // -1 means unreadable / not present.
    struct PanelData
    {
        bool available = false;
        int p1_damage = -1;
        int p2_damage = -1;
        int p1_combo = -1;
        int p2_combo = -1;
    };

    // Reads the center attack-data panel numbers using the num/*.png digit
    // templates. Independent from the frame meter bar reader.
    class AttackPanelReader
    {
    public:
        AttackPanelReader();
        ~AttackPanelReader();

        void set_template_pack_path(const std::string &path);
        void init_templates();

        // Read the center attack-data panel from a normalized 1920x1080 BGR frame.
        bool read(const cv::Mat &normalized_frame, PanelData &out) const;

    private:
        struct DigitTemplate
        {
            int w = 0;
            int h = 0;
            std::vector<float> tprime; // 平均除去済みテンプレート (h*w)
            double norm = 0.0;
            double norm_sq = 0.0;
        };

        std::string template_pack_path_;
        std::array<DigitTemplate, 10> digit_templates_;
        bool templates_loaded_ = false;

        // Per-ROI cache for skipping OCR when the bright digit mask is
        // unchanged (background behind the translucent panel changes every frame).
        mutable std::array<bool, 4> roi_cache_valid_ = {false, false, false, false};
        mutable std::array<int, 4> roi_cache_value_ = {-1, -1, -1, -1};
        mutable std::vector<unsigned char> cache_mask_;
        mutable std::vector<unsigned char> cur_mask_;

        bool read_number(const cv::Mat &gray, int x0, int x1, int y0, int y1, int &value) const;
    };

} // namespace sf6

#endif // ATTACK_PANEL_H
