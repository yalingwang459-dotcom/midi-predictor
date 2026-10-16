#include "Score.h"
#include <iostream>
#include <limits>
using namespace studio;
void require(bool value, const char* reason) { if (!value) throw std::runtime_error(reason); }
int main() {
    int checks = 0;
    try {
        Score score;
        Track lead; lead.id = "lead"; lead.notes = {{60, 0, 1, 80}, {60, 1, 1, 90}};
        Track bass; bass.id = "bass"; bass.instrument = "bass"; bass.notes = {{36, 0, 4, 60}};
        score.tracks = {lead, bass}; score.tempo = 120;
        auto events = compile(score, 48000);
        require(events.size() == 6, "multitrack events"); ++checks;
        require(events[2].sample == 24000 && !events[2].on && events[3].on, "off before on at retrigger"); ++checks;
        EventCursor cursor; cursor.reset(events);
        std::vector<Event> delivered;
        for (int i = 0; i < 400; ++i) {
            const auto position = cursor.samplePosition();
            cursor.block(257, [&](Event e, int offset) {
                require(offset >= 0 && offset < 257 && position + offset == e.sample, "sample-accurate offset");
                delivered.push_back(e);
            });
        }
        require(delivered.size() == events.size(), "no missing or duplicated block-boundary events"); ++checks;
        auto region = compile(score, 48000, 0.5, 1.5);
        require(region.front().sample == 0 && region.back().sample == 24000, "region clips crossing notes"); ++checks;
        score.tracks[1].mute = true;
        require(compile(score, 48000).size() == 4, "mute"); ++checks;
        score.tracks[1].mute = false; score.tracks[1].solo = true;
        require(compile(score, 48000).size() == 2, "solo"); ++checks;
        History history(score); Score changed = score; changed.tracks[0].notes[0].pitch = 67;
        history.commit(changed); history.undo();
        require(history.score().tracks[0].notes[0].pitch == 60, "undo preserves source");
        history.redo(); require(history.score().tracks[0].notes[0].pitch == 67, "redo"); ++checks;
        changed.tempo = std::numeric_limits<double>::quiet_NaN();
        bool rejected = false; try { history.commit(changed); } catch (...) { rejected = true; }
        require(rejected && history.score().tracks[0].notes[0].pitch == 67, "invalid commit atomic"); ++checks;
        history.undo(); history.commit(score); require(!history.redo(), "new edit drops redo branch"); ++checks;
        score.tracks[0].notes[0].duration = -1; rejected = false;
        try { compile(score, 48000); } catch (...) { rejected = true; }
        require(rejected, "negative duration rejected"); ++checks;
        score.tracks[0].notes[0].duration = 1; score.tracks[1].id = "lead"; rejected = false;
        try { validate(score); } catch (...) { rejected = true; }
        require(rejected, "duplicate track IDs rejected"); ++checks;
        std::cout << checks << " core checks passed\n";
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
