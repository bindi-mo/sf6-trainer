#ifndef FRAME_METER_TRACKER_H
#define FRAME_METER_TRACKER_H

#include "frame_meter.h"
#include "attack_panel.h"
#include <deque>
#include <string>
#include <vector>

namespace sf6
{

    struct FmActionFact
    {
        int player = 1;            // 1 = P1, 2 = P2
        int start_frame = 0;       // first frame of the startup block
        int end_frame = 0;         // last frame of the action
        int active_start_frame = -1;
        int active_end_frame = -1;
        int measured_startup = 0;  // green cells + 1
        int measured_active = 0;   // magenta cells
        int measured_recovery = 0; // blue cells
        int measured_total = 0;    // green + magenta + blue cells
        std::string outcome;       // hit / block / counter / whiff / unknown
        int hit_frame = -1;
        std::string opp_state_at_hit; // "none" when no hit
        double confidence = 0.0;
    };

    // Consumes per-frame frame meter bars + telemetry and derives completed
    // measured actions (frame data) and their outcome.
    class FrameMeterTracker
    {
    public:
        FrameMeterTracker();

        void reset();

        // Process one battle frame. Returns actions finalized on this frame.
        std::vector<FmActionFact> update(int frame,
                                         const FrameMeterBars &bars,
                                         const PanelData &panel,
                                         double hp_p1, double hp_p2,
                                         double drive_p1, double drive_p2);

        // Flush pending actions at the end of the scanned range.
        std::vector<FmActionFact> finish();

    private:
        struct Sample
        {
            int frame = 0;
            double hp_p1 = 0.0, hp_p2 = 0.0;
            double drive_p1 = 0.0, drive_p2 = 0.0;
            FmState state_p1 = FmState::Empty;
            FmState state_p2 = FmState::Empty;
            int panel_p1 = -1, panel_p2 = -1;
        };

        struct PlayerState
        {
            bool has_prev_run = false;
            MeterRun prev_run;
            int prev_run_first_frame = 0;

            bool have_action = false;
            int start_frame = 0;
            int startup_len = 0;
            int active_len = 0;
            int recovery_len = 0;
            int phase = 0; // 0 none, 1 startup, 2 active, 3 recovery
            int active_first_frame = -1;
            int recovery_first_frame = -1;
        };

        void on_block_complete(int player, PlayerState &ps, FmState state, int len,
                               int first_frame, int current_frame,
                               std::vector<FmActionFact> &out);
        void finalize_action(int player, PlayerState &ps, int end_frame,
                             std::vector<FmActionFact> &out);
        FmActionFact judge(int player, const PlayerState &ps, int end_frame) const;
        const Sample *find_sample(int frame) const;
        const Sample *sample_before(int frame) const;

        PlayerState p1_;
        PlayerState p2_;
        std::deque<Sample> history_;
    };

} // namespace sf6

#endif // FRAME_METER_TRACKER_H
